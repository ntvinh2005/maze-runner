"""Deterministic matches and replays for the five-inhabitant simulator."""
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .v4_match import ADMINS, V31_CHECKPOINT, choose_admin, digest
from .v5_agents import CHECKPOINT, DETECTOR, SABOTAGE, Mind5, load5
from .v5_world import Action,COLORS,CHARACTERS,Rules5,World5

RUNNERS = {"teacher":"V5 field teacher · scripted","learned":"V5 specialized team · learned imitation"}
SABOTEURS = {"mimic":"Loyal-policy control","scripted":"Key-custody heuristic · scripted",
             "random":"Random legal controller","learned":"V5 Saboteur · learned terminal policy gradient"}
DETECTORS = ("heuristic","random","learned","none")


def setup(size=17,mode="specialized",population=None,difficulty="standard",**overrides):
    n = population if population is not None else 4 if mode=="classic" else 5
    creatures = {"calm":(0,0),"standard":(1,2) if size<=17 else (2,4),"hunt":(3,5)}[difficulty]
    options = dict(size=size,mode=mode,population=n,day_creatures=creatures[0],night_creatures=creatures[1])
    options.update(overrides)
    return Rules5(**options)


def play(rules,seed,runner="teacher",admin="static",saboteur="scripted",detection="heuristic",*,
         model=None,sab_model=None,detector=None,admin_model=None,record=False,teacher_roll=False,
         collect=False,sab_collect=False,collect_detection=False,sample=False,shuffled=False):
    world = World5(rules,seed)
    player_rng = [np.random.default_rng([seed,i,109]) for i in range(rules.population)]
    administration = np.random.default_rng([seed,398])
    if runner=="learned" and model is None:
        model=load5(CHECKPOINT)
    if rules.mode=="hidden" and saboteur=="learned" and sab_model is None:
        sab_model=load5(SABOTAGE)
    if admin=="transferred" and admin_model is None:
        from .admin31 import read_model
        admin_model=read_model(Path(V31_CHECKPOINT))
    if detection=="learned" and detector is None:
        detector=load5(DETECTOR,detector=True)
    minds = [Mind5() for _ in world.positions]
    board = world.board.tolist() if record else None
    frames,examples,adversarial,ballot_examples = [],[],[],[]
    transitions = 0
    while not world.done:
        pair = None
        if world.opportunity and admin!="static":
            legal = world.options()
            pair = legal[choose_admin(world,legal,admin,administration,admin_model)]
            world.edit(pair,legal)
        actions, replans = [], []
        for i,mind in enumerate(minds):
            if not world.active(i):
                actions.append(Action())
                continue
            transitions += 1
            ability = world.tools(i)
            speech = world.dialogue.offers(world,i)
            view = world.local[i]
            if shuffled and view["social"]:
                # Reception-time ablation. Keep delivery provenance and phrase in the recorded engine.
                view = dict(view,social=[],reports=[])
            is_sab = i==world.saboteur
            ids = sorted(world.met[i]) if world.hearing and (detection!="none" or collect_detection) else []
            local_model = (sab_model if is_sab and saboteur=="learned" else
                           None if is_sab and saboteur=="scripted" else model)
            controlled_sab = is_sab and saboteur=="scripted"
            move,entry,belief,blocked = mind.pick5(
                view,speech,ability,ids,local_model,detector,player_rng[i],
                teacher=teacher_roll and not is_sab,sab=controlled_sab,
                sampled=sample and (collect or is_sab),record_train=(
                    (collect and not is_sab) or (sab_collect and is_sab)),random_vote=detection=="random")
            if detection=="none":
                move=Action(move.move,move.tool,move.speak,-1,move.aim,move.boost)
            if is_sab and saboteur=="random":
                rng=player_rng[i]
                move=Action(int(rng.integers(5)),int(rng.integers(len(ability))),int(rng.integers(len(speech))),
                            move.vote,move.aim)
            if entry is not None:
                if is_sab:
                    adversarial.append((world.tick,entry))
                else:
                    examples.append(entry)
            if collect_detection and belief is not None and not is_sab:
                ballot_examples.extend((features,float(j==world.saboteur)) for j,features in zip(ids,belief))
            if blocked is not None:
                world.event("replan",runner=i,cell=blocked)
                replans.append((i,blocked))
            actions.append(move)
        world.step5(actions)
        if record:
            frames.append(dict(actions=[asdict(a) for a in actions],edit=pair,replans=replans,state=world.snapshot()))
    row = summary(world,transitions)
    data=None
    if record:
        data = dict(schema=5,source="simulation",seed=seed,rules=asdict(rules),board=board,
                    layout=dict(zones=world.layout.zones.tolist(),radius=world.layout.radius,glade=world.layout.glade,
                                gates=world.layout.gates,slots=world.layout.slots,exit=world.layout.exit,climbs=world.climbs),
                    characters=[dict(id=i,name=CHARACTERS[i],color=COLORS[i],capability=cap)
                                for i,cap in enumerate(world.capabilities)],
                    spectator=dict(saboteur=world.saboteur,reveal_tick=world.tick,
                                   hidden_policy=SABOTEURS[saboteur] if rules.mode=="hidden" else None,
                                   detector=detection),
                    policies=dict(runner=RUNNERS[runner],admin=ADMINS[admin]),
                    initial=world.initial,frames=frames,events=world.events,outcome=row,
                    digest=digest(world.snapshot()))
    return row,data,examples,adversarial,ballot_examples


def summary(world,transitions):
    row = dict(seed=world.seed,**world.results(),transitions=transitions)
    for k in ("speech","speech_delivered","hold","climb_landed","sprint","warning","shift","key_transfer","replan"):
        row[k] = sum(e["kind"]==k for e in world.events)
    row["replies"] = sum(e["kind"]=="speech" and e["reply"] is not None for e in world.events)
    row["saboteur_reward"] = world.saboteur_reward() if world.rules.mode=="hidden" else 0.
    return row


def verify5(data):
    if data["schema"]!=5 or data["source"]!="simulation":
        raise ValueError("Expected a V5 simulation recording")
    # Schema-5 recordings created before climb limits used unrestricted climbs.
    rules = {"climb_once_per_phase":False, **data["rules"]}
    w = World5(Rules5(**rules),data["seed"])
    if w.board.tolist()!=data["board"] or digest(w.initial)!=digest(data["initial"]):
        raise ValueError("Initial world mismatch")
    topology = dict(zones=w.layout.zones.tolist(),radius=w.layout.radius,glade=w.layout.glade,
                    gates=w.layout.gates,slots=w.layout.slots,exit=w.layout.exit,climbs=w.climbs)
    original_cast = [dict(id=i,name=CHARACTERS[i],color=COLORS[i],capability=cap) for i,cap in enumerate(w.capabilities)]
    if digest(topology)!=digest(data["layout"]) or original_cast!=data["characters"]:
        raise ValueError("Topology or capability mismatch")
    transitions = 0
    for frame in data["frames"]:
        transitions += sum(w.active(i) for i in range(len(w.positions)))
        if frame["edit"] is not None:
            w.edit(tuple(map(tuple,frame["edit"])),w.options())
        for i,p in frame["replans"]:
            w.event("replan",runner=i,cell=p)
        actions = []
        for a in frame["actions"]:
            actions.append(Action(a["move"],a["tool"],a["speak"],a["vote"],
                                  None if a["aim"] is None else tuple(a["aim"]),a["boost"]))
        w.step5(actions)
        if digest(w.snapshot())!=digest(frame["state"]):
            raise ValueError(f"V5 state mismatch at tick {w.tick}")
    if (not w.done or digest(w.snapshot())!=data["digest"] or digest(w.events)!=digest(data["events"])
        or w.saboteur!=data["spectator"]["saboteur"] or w.tick!=data["spectator"]["reveal_tick"]
        or data["outcome"]!=summary(w,transitions)):
        raise ValueError("V5 replay does not reconstruct its events and faction outcomes")
    return True
