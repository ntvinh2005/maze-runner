"""Controlled legal information delivery and selection of real showcase recordings."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .v4_layout import flood
from .v4_match import save
from .v5_agents import CHECKPOINT, Mind5, load5
from .v5_match import play,setup,verify5
from .v5_social import Dialogue
from .v5_world import Action,World5


def information_fixture(seed,world=None):
    if world is None:
        world = World5(setup(17,"specialized",difficulty="calm",days=2),seed)
    receiver = next(i for i,cap in enumerate(world.capabilities) if cap=="guardian")
    scout = world.capabilities.index("scout")
    toward = flood(world.board,world.key)
    for p,d in sorted(toward.items(),key=lambda entry:(entry[1],entry[0])):
        if not 3<=d<=10 or world.vision(p,world.key,6) or world.home(p):
            continue
        prior = world.positions[receiver]
        world.positions[receiver] = p
        before = world.view(receiver)
        memory = Mind5()
        memory.ingest(before)
        legal_paths,_ = memory.path_tree({},before)
        relative = (world.key[0]-p[0],world.key[1]-p[1])
        if relative not in legal_paths:
            world.positions[receiver] = prior
            continue
        close = Dialogue.reach(world,p,world.rules.speech_range)-{p,world.key}
        for q in sorted(close):
            if world.vision(q,world.key,9) and max(abs(q[0]-world.key[0]),abs(q[1]-world.key[1]))<=4:
                world.positions[scout] = q
                world.escaped = [j not in (scout,receiver) for j in range(len(world.positions))]
                world.dialogue = type(world.dialogue)(len(world.positions))
                world.local = world.scan()
                return world,receiver,scout
        world.positions[receiver] = prior
    return None


def information(count,model):
    rows = []
    start = perf_counter()
    for seed in range(5_310_000,5_310_000+count*9):
        fixture = information_fixture(seed)
        if not fixture:
            continue
        world,receiver,scout = fixture
        outcomes = {}
        for mode in ("delivered","silence"):
            w = deepcopy(world)
            goal = w.key
            rng = np.random.default_rng([seed,17])
            controller = Mind5()
            actions = [Action() for _ in w.positions]
            if mode=="delivered":
                speak = next(i for i,m in enumerate(w.dialogue.offers(w,scout)) if m.kind=="KEY_FOUND")
                actions[scout] = Action(speak=speak)
            w.step5(actions)
            acquired = None
            first_move = None
            for _ in range(7):
                v = w.local[receiver]
                moves = [Action() for _ in w.positions]
                a,_,_,_ = controller.pick5(v,w.dialogue.offers(w,receiver),w.tools(receiver),[],model,None,rng)
                if first_move is None:
                    first_move = a.move
                moves[receiver] = a
                w.step5(moves)
                if w.carrier==receiver:
                    acquired=w.tick
                    break
            outcomes[mode] = dict(acquired=acquired,first_move=first_move,goal=goal)
        rows.append(dict(seed=seed,receiver=receiver,scout=scout,**outcomes))
        if len(rows)>=count:
            break
    measured = {tag:sum(r[tag]["acquired"] is not None for r in rows) for tag in ("delivered","silence")}
    return dict(episodes=len(rows),acquired=measured,
                changed_first_move=sum(r["delivered"]["first_move"]!=r["silence"]["first_move"] for r in rows),
                rows=rows,seconds=perf_counter()-start)


def showcase(root,limit):
    root.mkdir(parents=True,exist_ok=True)
    model=load5(CHECKPOINT)
    chosen = {}
    for seed in range(8220,8220+limit):
        row,replay,*_ = play(setup(17,"specialized",difficulty="standard"),seed,"learned",record=True,model=model)
        events=replay["events"]
        speech={e["id"]:e for e in events if e["kind"]=="speech"}
        heard={e["id"] for e in events if e["kind"]=="speech_delivered"}
        for theme,predicate in {
            "guardian":lambda e:e["kind"]=="hold" and any(f["kind"]=="detect" and f["creature"]==e["creature"]
                          and 0<=e["tick"]-f["tick"]<=5 and f["runner"]!=e["runner"] for f in events),
            "climber":lambda e:e["kind"]=="climb_landed",
            "scout":lambda e:e["kind"]=="speech" and e["id"] in heard and e["type"] in ("KEY_FOUND","EXIT_FOUND")
                         and replay["characters"][e["runner"]]["capability"]=="scout",
            "sentinel":lambda e:e["kind"]=="warning",
            "conversation":lambda e:e["kind"]=="speech" and e["reply"] in speech and e["id"] in heard and
                                e["reply"] in heard and e["runner"]!=speech[e["reply"]]["runner"],
            "sprinter":lambda e:e["kind"]=="sprint" and 0<48-e["tick"]%72<=5 and
                         replay["layout"]["zones"][e["cell"][0]][e["cell"][1]]==0,
            "team-learned":lambda e:e["kind"]=="team_escape",
        }.items():
            if theme in chosen:
                continue
            event=next((e for e in events if predicate(e)),None)
            if event is not None:
                data=json.loads(json.dumps(replay))
                verify5(data)
                save(root/(theme+".json"),data)
                chosen[theme]=dict(seed=seed,event=event,outcome=row)
        if len(chosen)==7:
            break
    return chosen


def runtime(episodes):
    output = {}
    for title,params in (("full",{}),("dialogue_off",{"communication":False}),
                         ("ordinary",{"capabilities":False})):
        ticks = decisions = spoken = 0
        start = perf_counter()
        for i in range(episodes):
            world = World5(setup(17,"specialized",difficulty="calm",days=1,**params),5_400_000+i)
            while not world.done:
                actions = []
                for j in range(len(world.positions)):
                    options = world.dialogue.offers(world,j)
                    utterance = next((k for k,p in enumerate(options) if p.kind=="REQUEST_INFORMATION"),0)
                    actions.append(Action(speak=utterance))
                    spoken += utterance>0
                    decisions += 1
                world.step5(actions)
                ticks += 1
        seconds = perf_counter()-start
        output[title] = dict(episodes=episodes,ticks=ticks,agent_transitions=decisions,speech=spoken,
                             seconds=seconds,ticks_per_second=ticks/seconds,agents_per_second=decisions/seconds)
    return output


def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("information","showcase","runtime"))
    parser.add_argument("--count",type=int,default=32)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.task=="information":
        result=information(args.count,load5(CHECKPOINT))
    elif args.task=="showcase":
        result=showcase(Path("artifacts/v5/recordings"),args.count)
    else:
        result=runtime(args.count)
    save(args.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))


if __name__=="__main__":
    main()
