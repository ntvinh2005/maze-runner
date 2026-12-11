"""Deterministic V5.2 play, replay reconstruction, and branchable policy state."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .v4_match import ADMINS, V31_CHECKPOINT, choose_admin, digest
from .v5_agents import DETECTOR,load5
from .v5_world import Action,CHARACTERS,COLORS
from .v52_agents import CHECKPOINT,WARDEN,Mind52,load52
from .v52_world import Rules52,World52
from .v522_keys import KeyCouncilWorld

PRESETS=("navigation","needs","farming","light","standard","strong-night","integrated","predator-night")
ECONOMIES={"balanced":"Balanced · V5.2.1","legacy":"Legacy · V5.2"}
TEAM={"teacher":"V5.2 survival heuristic · scripted","learned":"V5.2 travel-balanced imitation · learned"}
WARDENS={"mimic":"Loyal-policy control","passive":"Passive Warden · scripted","scripted":"Community Warden · scripted",
         "random":"Random legal Warden · scripted","learned":"V5.2 Warden · learned"}


def setup(size=17,preset="farming",mode="specialized",population=None,*,economy="legacy",**overrides):
    if preset not in PRESETS or economy not in ECONOMIES:
        raise ValueError("Unknown survival scenario or economy preset")
    day,night = (1,2) if size<=17 else (2,4)
    if preset in ("navigation","needs","farming"):
        day=night=0
    elif preset in ("strong-night","integrated","predator-night"):
        night=4 if size<=17 else 5
    strong=preset in ("strong-night","integrated","predator-night")
    n=population if population is not None else 4 if mode=="classic" else 5
    daylight=(64 if size<=17 else 91) if preset!="standard" else 48
    params=dict(size=size,mode=mode,population=n,day_creatures=day,night_creatures=night,
                needs=preset!="navigation",farming=preset not in ("needs","navigation"),
                explicit_unlock=preset!="navigation",days=4,ticks=daylight+27,daylight=daylight,
                night_chase=1 if strong else 2,night_patrol=2 if strong else 3,
                night_sensing=6 if strong else 5,night_search=11 if strong else 8)
    if size==31 and preset!="standard":
        params.update(ticks=124,daylight=97)
    if preset=="predator-night":
        params.update(predator="branches",measure_creatures=True)
    if economy=="balanced":
        params.update(economy=economy,initial_satiety=100.,awake_hunger=.28,sleep_hunger=.10,
                      movement_hunger=.10,awake_energy=.40,movement_energy=.20,
                      farming_energy=.45,climbing_energy=4.,holding_energy=4.,
                      normalize_passive=True,recovery_actions=True,track_needs=True)
    params.update(overrides)
    return Rules52(**params)


class Session52:
    def __init__(self,rules,seed,world=None):
        self.world=world if world is not None else (KeyCouncilWorld if rules.access_keys==2 else World52)(rules,seed)
        self.minds=[Mind52() for _ in self.world.positions]
        self.rng=[np.random.default_rng([seed,i,501]) for i in range(rules.population)]
        self.vote_rng=[np.random.default_rng([seed,i,502]) for i in range(rules.population)]
        self.admin_rng=np.random.default_rng([seed,782])
        self.transitions=0

    def offers(self,world,i):
        return world.dialogue.offers(world,i)

    def actions(self,model,warden_model,runner,warden,detector,detection,*,collect=False,
                teacher=False,sample=False,collect_warden=False,collect_detection=False,
                trace=None,frugal_teacher=False):
        world=self.world
        batch,entries=[],[]
        for i,mind in enumerate(self.minds):
            if not world.active(i):
                batch.append(Action())
                continue
            self.transitions+=1
            is_warden=i==world.saboteur
            agent=warden_model if is_warden and warden=="learned" else (
                None if is_warden and warden!="mimic" else model)
            policy=warden if is_warden else "scripted"
            if is_warden and warden=="mimic":
                is_warden=False
            ids=sorted(world.met[i]) if detection!="none" and world.rules.population==5 else []
            actor_trace=None
            if trace is not None and (collect and not is_warden or collect_warden and is_warden):
                actor_trace=lambda item,logp,value:trace.append((world.tick,i,item,logp,value))
            action,data,belief=mind.decide(world.local[i],self.offers(world,i),world.tools(i),ids,
                agent,detector,self.rng[i],teacher=(runner=="teacher" or teacher) and not is_warden,
                warden=is_warden,mode=policy,sample=sample and ((not is_warden and collect and not teacher
                and runner=="learned") or (is_warden and collect_warden)), detection=detection,
                collect=collect and not is_warden or collect_warden and is_warden,vote_rng=self.vote_rng[i],
                trace=actor_trace,frugal_teacher=frugal_teacher)
            if collect_detection and belief is not None and not is_warden:
                entries.extend((x,float(j==world.saboteur)) for j,x in zip(ids,belief))
            if data is not None:
                entries.append((world.tick,data))
            batch.append(action)
        return batch,entries


def play(rules,seed,runner="teacher",admin="static",warden="scripted",*,record=False,model=None,
         warden_model=None,detection="heuristic",detector=None,collect=False,sample=False,teacher=False,
         session=None,collect_warden=False,collect_detection=False,control=None,control_label=None,
         trace=None,frugal_teacher=False,deadline=None,admin_decider=None,admin_label=None,warden_label=None,
         transition_events=None,observer=None,stop_tick=None):
    s=session or Session52(rules,seed)
    w=s.world
    if runner=="learned" and model is None:
        model=load52(CHECKPOINT)
    if rules.mode=="hidden" and warden=="learned" and warden_model is None:
        warden_model=load52(WARDEN)
    if detection=="learned" and detector is None:
        detector=load5(DETECTOR,detector=True)
    administrator=None
    if admin=="transferred":
        from .admin31 import read_model
        administrator=read_model(Path(V31_CHECKPOINT))
    initial_board=w.board.tolist() if record else None
    flat,examples=[],[]
    advance=getattr(w,"advance_admin",None)
    while not w.done:
        if (deadline is not None and perf_counter()>=deadline) or (stop_tick is not None and w.tick>=stop_tick):
            return dict(summary(s),truncated=True),None,examples
        event_start=len(w.events)
        if advance:
            advance()
        pair=None
        if w.opportunity and (admin!="static" or admin_decider is not None):
            legal=w.options()
            which=(admin_decider(w,legal,s.admin_rng) if admin_decider is not None
                   else choose_admin(w,legal,admin,s.admin_rng,administrator))
            pair=legal[which]
            w.edit(pair,legal)
        if control is None:
            actions,entries=s.actions(model,warden_model,runner,warden,detector,detection,collect=collect,
                                       teacher=teacher,sample=sample,collect_warden=collect_warden,
                                       collect_detection=collect_detection,trace=trace,frugal_teacher=frugal_teacher)
        else:
            actions,entries=control(w),[]
            s.transitions+=sum(w.active(i) for i in range(len(w.positions)))
        examples.extend(entries)
        w.step5(actions)
        if observer is not None:
            observer(s,actions,w.events[event_start:])
        if transition_events is not None:
            transition_events.append(w.events[event_start:])
        if record:
            flat.append(dict(actions=[asdict(a) for a in actions],edit=pair,state=w.snapshot(),
                             goals=[m.goal_label for m in s.minds]))
    row=summary(s)
    if not record:
        return row,None,examples
    body=dict(schema=52,source="simulation",seed=seed,rules=asdict(rules),board=initial_board,
              layout=layout(w),characters=cast(w),
              policies=dict(runner=control_label or TEAM[runner],admin=admin_label or ADMINS[admin]),
              spectator=dict(saboteur=w.saboteur,reveal_tick=w.tick,role="Warden",
                             hidden_policy=(warden_label or WARDENS[warden]) if rules.mode=="hidden" else None,detector=detection),
              initial=w.initial,frames=flat,events=w.events,outcome=row,digest=digest(w.snapshot()))
    return row,body,examples


def layout(w):
    return dict(zones=w.layout.zones.tolist(),radius=w.layout.radius,glade=w.layout.glade,
                gates=w.layout.gates,slots=w.layout.slots,exit=w.layout.exit,climbs=w.climbs,
                farm=[c.cell for c in w.crops],beds=w.beds,store=w.store)


def cast(w):
    return [dict(id=i,name=CHARACTERS[i],color=COLORS[i],capability=cap) for i,cap in enumerate(w.capabilities)]


def summary(s):
    w=s.world
    row=dict(seed=w.seed,**w.results(),transitions=s.transitions)
    for k in ("detect","hit","sleep","rest","plant","tend","climb","hold","speech_delivered","shift"):
        row[k]=sum(e["kind"]==k for e in w.events)
    row["reward_warden"]=w.saboteur_reward() if w.saboteur is not None else 0.
    return row


def verify52(data):
    if data["schema"] not in (52,57,58,581,59,591) or data["source"]!="simulation":
        raise ValueError("Expected a supported survival simulation recording")
    decode_edit=lambda edit:tuple(map(tuple,edit))
    if data["schema"] in (57,58,581,59,591):
        from .v57_world import decode_edit
        if data["schema"]==591:
            from .v591_world import Rules591 as Rules, make_world
        elif data["schema"]==59:
            from .v59_world import Rules59 as Rules, make_world
        elif data["schema"]==581:
            from .v581_world import Rules581 as Rules, make_world
        elif data["schema"]==58:
            from .v58_world import Rules58 as Rules, make_world
        else:
            from .v57_world import Rules57 as Rules, make_world
        rules=Rules(**data["rules"])
        s=Session52(rules,data["seed"],make_world(rules,data["seed"]))
    elif "exit_communication" in data["rules"]:
        from .v55_world import Rules55, make_world
        rules=Rules55(**data["rules"])
        s=Session52(rules,data["seed"],make_world(rules,data["seed"]))
    else:
        s=Session52(Rules52(**data["rules"]),data["seed"])
    w=s.world
    if (w.board.tolist()!=data["board"] or digest(w.initial)!=digest(data["initial"])
        or digest(layout(w))!=digest(data["layout"]) or cast(w)!=data["characters"]):
        raise ValueError("V5.2 initial world mismatch")
    if data["schema"] in (59,591) and digest(w.evidence)!=digest(data["expedition"]["initial"]):
        raise ValueError("Initial expedition evidence mismatch")
    for frame in data["frames"]:
        s.transitions+=sum(w.active(i) for i in range(len(w.positions)))
        if data["schema"] in (57,58,581,59,591):
            w.advance_admin()
        if frame["edit"] is not None:
            w.edit(decode_edit(frame["edit"]),w.options())
        actions=[Action(**dict(a,aim=None if a["aim"] is None else tuple(a["aim"]))) for a in frame["actions"]]
        if data["schema"] in (59,591):
            from .v59_world import loyal_reward, reward_snapshot
            before=reward_snapshot(w)
        w.step5(actions)
        if data["schema"] in (59,591):
            report=data["expedition"]["records"][w.tick-1]
            _, reward=loyal_reward(w,before)
            if any(digest(report[key])!=digest(value) for key,value in
                   (("energy",w.energy_ledger),("walks",w.walks),("knowledge",w.evidence),("reward",reward))):
                raise ValueError(f"Expedition evidence mismatch at tick {w.tick}")
        if digest(w.snapshot())!=digest(frame["state"]):
            raise ValueError(f"V5.2 state mismatch at tick {w.tick}")
    if (not w.done or digest(w.snapshot())!=data["digest"] or digest(w.events)!=digest(data["events"])
        or w.saboteur!=data["spectator"]["saboteur"] or w.tick!=data["spectator"]["reveal_tick"]
        or data["outcome"]!=summary(s)):
        raise ValueError("V5.2 outcome does not reconstruct")
    return True
