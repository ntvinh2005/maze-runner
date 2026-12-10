"""Headless orchestration and versioned replay reconstruction."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .v4_agents import Mind4, ROOT_CHECKPOINT, load_v4
from .v4_layout import earliest, flood
from .v4_world import Rules4, World4, manhattan
from .world import MOVES

V31_CHECKPOINT = "artifacts/v31/imitation-17/best.pt"
CHECKPOINTS = {"trained":ROOT_CHECKPOINT, "survival":"artifacts/v4-training/survival/best.pt"}
RUNNERS = {"teacher":"V4 field heuristic · scripted", "witness":"Temporal witness · privileged",
           "trained":"V4 contextual Runner · imitation", "survival":"V4 survival Runner · imitation"}
ADMINS = {"static":"Static", "random":"Random legal · scripted", "delay":"Route delay · scripted",
          "geometry":"Nearby disruption · scripted", "transferred":"V3.1 Administrator · experimental transfer"}


def admin_features(world,legal):
    """Adapt familiar route features, leaving removed pressure-plate features zero."""
    n = world.rules.size
    population = len(world.positions)
    board = world.board
    features = np.zeros((len(legal),41),np.float32)
    active = [p for i,p in enumerate(world.positions) if world.active(i)]
    primary = world.key if world.key is not None else world.layout.exit
    sites = (primary,world.layout.exit,(n//2,n//2))
    before = [flood(board,p) for p in sites]
    features[:,4:10] = (world.tick/world.rules.horizon,world.budget/max(1,world.rules.budget),
                        0,float(world.key is not None)/2,sum(world.escaped)/population,1)
    features[:,11:16] = (world.night,world.phase/world.rules.ticks,len(active)/population,
                          len(world.creatures)/8,np.mean([before[0][p] for p in active])/n)
    features[:,16:18] = (max(before[1][p] for p in active)/n,np.mean([before[2][p] for p in active])/n)
    for i,(a,b) in enumerate(legal[1:],1):
        copy = board.copy()
        copy[a],copy[b] = 1,0
        features[i,:4] = np.array([*a,*b])/(n-1)
        features[i,9:11] = (0,world.rules.edit_cost*4)
        delta = []
        for offset,(p,old) in zip((18,24,27),zip(sites,before)):
            depths = flood(copy,p)
            ds = np.array([depths[q]-old[q] for q in active])
            features[i,offset:offset+3] = (ds.mean()/n,ds.max()/n,ds.min()/n)
            delta.append(ds)
        ds = min(manhattan(q,b) for q in active)
        od = min(manhattan(q,a) for q in active)
        features[i,31:36] = (np.mean(delta[0]>0),np.mean(delta[0]<0),ds/n,od/n,
                              sum(manhattan(q,b)==1 for q in active)/population)
    return features


def choose_admin(world,legal,opponent,rng,model):
    if len(legal)==1 or opponent=="static":
        return 0
    if opponent=="random":
        return int(rng.integers(len(legal)))
    scores = admin_features(world,legal)
    if opponent=="transferred":
        with torch.inference_mode():
            out,_ = model(None,torch.from_numpy(scores),torch.ones(len(scores),dtype=torch.bool))
        return int(out.argmax())
    if opponent=="delay":
        rank = scores[:,18]+.6*scores[:,24]+.23*scores[:,27]
    else:
        rank = .7*scores[:,18]+.5*scores[:,31]+.2*scores[:,35]-.22*scores[:,33]
    rank[0] = .018
    return int(rank.argmax())


def witness_move(world,i):
    p = world.positions[i]
    target = world.layout.exit if world.carrier is not None or world.opened else world.key
    if p==target:
        return 0
    arrivals,parents = earliest(world.board,p,world.tick,world.rules,world.gate_edges,target)
    q = target
    if q not in parents:
        return 0
    while parents[q]!=p:
        q = parents[q]
    return MOVES.index((q[0]-p[0],q[1]-p[1])) if arrivals[q]==world.tick+1 else 0


def study(world):
    count = lambda kind:sum(e["kind"]==kind for e in world.events)
    shifts = count("shift")
    won = all(world.escaped)
    dawn = [e["tick"] for e in world.events if e["kind"]=="dawn"]
    return dict(seed=world.seed,ticks=world.tick,success=won,escaped=sum(world.escaped),
                survived=sum(h>0 for h in world.health),key_discovered=count("key_discovered")>0,
                key_acquired=count("key_acquired")>0,exit_discovered=count("exit_discovered")>0,
                unlocked=world.opened, detections=count("detect"),hits=count("hit"),
                replan=count("replan"), shifts=shifts,radio=count("radio"),
                cost=round(shifts*world.rules.edit_cost,5),admin_return=(1 if not won else -1)-shifts*world.rules.edit_cost,
                lockouts=sum(len(e["outside"]) for e in world.events if e["kind"]=="gates_closed"),
                dawns=len(dawn))


def run(rules,seed,runner="teacher",admin="random",*,record=False,collect=False,model=None,
        admin_model=None,sampled=False,label=None):
    world = World4(rules,seed)
    minds = [Mind4() for _ in world.positions]
    rng = np.random.default_rng([seed,124])
    admin_rng = np.random.default_rng([seed,331])
    board = world.board.tolist() if record else None
    if runner in CHECKPOINTS and model is None:
        model = load_v4(CHECKPOINTS[runner])
    if admin=="transferred" and admin_model is None:
        from .admin31 import read_model
        admin_model = read_model(Path(V31_CHECKPOINT))
    frames,examples = [],[]
    with torch.inference_mode():
        while not world.done:
            pair = None
            if world.opportunity and admin!="static":
                legal = world.options()
                i = choose_admin(world,legal,admin,admin_rng,admin_model)
                pair = legal[i]
                world.edit(pair,legal)
            moves,messages,replans = [],[],[]
            for i,mind in enumerate(minds):
                move,message = 0,("",(0,0))
                if world.active(i):
                    if runner=="witness":
                        move = witness_move(world,i)
                    else:
                        view = world.view(i)
                        view["scheduled"] = rules.gates
                        move,message,entry,halt = mind.pick(view,model,rng,collect,sampled)
                        if entry is not None:
                            examples.append(entry)
                        if halt is not None:
                            world.event("replan",runner=i,cell=halt)
                            replans.append((i,halt))
                moves.append(move)
                messages.append(message)
            world.step(moves,messages)
            if record:
                frames.append(dict(move=moves,messages=messages,edit=pair,replans=replans,state=world.snapshot()))
    row = study(world)
    replay = (dict(schema=4,source="simulation",seed=seed,rules=asdict(rules),board=board,
                   layout=dict(zones=world.layout.zones.tolist(),radius=world.layout.radius,
                               glade=world.layout.glade,gates=world.layout.gates,slots=world.layout.slots,
                               exit=world.layout.exit),initial=world.initial,frames=frames,
                   events=world.events,outcome=row,policies=dict(runner=label or RUNNERS[runner],admin=ADMINS[admin]),
                   digest=digest(world.snapshot())) if record else None)
    return row,replay,examples


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def verify4(replay):
    if replay["schema"]!=4 or replay["source"]!="simulation":
        raise ValueError("Expected a V4 simulator recording")
    world = World4(Rules4(**replay["rules"]),replay["seed"])
    topology = dict(zones=world.layout.zones.tolist(),radius=world.layout.radius,
                    glade=world.layout.glade,gates=world.layout.gates,slots=world.layout.slots,
                    exit=world.layout.exit)
    if (world.board.tolist()!=replay["board"] or digest(topology)!=digest(replay["layout"]) or
        digest(world.initial)!=digest(replay["initial"])):
        raise ValueError("Initial topology or state mismatch")
    for frame in replay["frames"]:
        if frame["edit"] is not None:
            world.edit(tuple(map(tuple,frame["edit"])),world.options())
        for i,p in frame["replans"]:
            world.event("replan",runner=i,cell=p)
        world.step(frame["move"],frame["messages"])
        if digest(world.snapshot())!=digest(frame["state"]):
            raise ValueError(f"Simulation mismatch at tick {world.tick}")
    if (not world.done or digest(world.snapshot())!=replay["digest"] or
        digest(world.events)!=digest(replay["events"]) or study(world)!=replay["outcome"]):
        raise ValueError("Recording does not reproduce its events or outcome")
    return True


def save(path,obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,separators=(",",":")),encoding="utf-8")
