"""Portable scenario bank reconstructed from real frozen-policy prefixes."""
import argparse
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from .v4_match import digest, save
from .v521 import TEAM
from .v52_agents import load52
from .v53 import init_worker, sha
from .v55_match import Session55, rules_for

REFERENCES = {"a0":TEAM,"a2":Path("artifacts/v54-training/a2/best.pt")}
SPLITS = {"train":5_880_000,"validation":5_890_000,"heldout":5_900_000}
STAGES = ("e1","e2","e3","e4")
POLICIES = {}
CACHED = OrderedDict()


def reference(name):
    if name not in POLICIES:
        path=REFERENCES[name]
        if name=="a0":
            POLICIES[name]=load52(path)
        else:
            from .v54 import load_actor
            POLICIES[name]=load_actor("a2",path)
    return POLICIES[name]


def fingerprint(s):
    w=s.world
    minds=[]
    for m in s.minds:
        minds.append(dict(cells=[(p,c.wall,c.feature,c.seen) for p,c in sorted(m.cells.items())],
                          visits=sorted(m.visits.items()),origin=m.origin,anchor=m.anchor,
                          goal=asdict(m.last_goal) if m.last_goal else None,started=m.started,
                          context=m.previous_context,contacts=sorted(m.contacts.items()),social=list(m.social),
                          threats=sorted(m.threats.items()),reports=[(item,val) for item,val in sorted(m.reports.items())],
                          objective=sorted(m.exit_information.items()),stale=m.stale_since,
                          resources=sorted(m.resources.items(),key=lambda item:repr(item[0]))))
    return digest(dict(state=w.snapshot(),board=w.board.tolist(),events=w.events,known=[sorted(k) for k in w.known],
                       intents=w.intentions,dialogue=list(w.dialogue.queue),incoming=w.dialogue.arrivals,
                       memories=[list(arr) for arr in w.dialogue.memory],minds=minds,
                       rng=[r.bit_generator.state for r in [*s.rng,*s.vote_rng,s.admin_rng,w.rng]]))


def advance(s,actor):
    w=s.world
    start=len(w.events)
    actions,_=s.actions(actor,None,"learned","scripted",None,"heuristic")
    w.step5(actions)
    events=w.events[start:]
    s.observe(actions,events)
    return actions,events


def prefix(seed,mode,preset,source,through=None,targets=()):
    s=Session55(rules_for(mode,preset),seed,mode)
    w=s.world
    actor=reference(source)
    markers=[]
    choices={}
    clones={}
    take=set(targets)
    action_chain=[]
    while not w.done and (through is None or w.tick<through):
        actions,events=advance(s,actor)
        action_chain.append([asdict(a) for a in actions])
        if w.tick in take:
            clones[w.tick]=(deepcopy(s),digest(action_chain))
        if through is not None:
            continue
        active=[i for i in range(w.rules.population) if w.active(i)]
        fresh={e["kind"] for e in events}
        signals=sorted(fresh & {"key_discovered","key_acquired","exit_discovered","exit_unlocked",
                                "sunset","starved","exhausted","hit","give_food"})
        if any(w.health[i]<w.max_health[i] for i in active):
            signals.append("injured")
        if sum(not w.home(w.positions[i]) for i in active) and any(w.home(w.positions[i]) for i in active):
            signals.append("split")
        if signals and (fresh or not markers or w.tick-markers[-1]["tick"]>=12):
            markers.append(dict(tick=w.tick,signals=signals))
        if w.done or not active or w.tick>w.rules.horizon-12:
            continue
        mixed=[bool(s.minds[i].exit_information) for i in active]
        reasons={}
        if w.opened and len(active)>=2:
            if sum(mixed) and (w.tick%12==0 or "exit_unlocked" in fresh):
                reasons["e1"]=sum(mixed)+8*("exit_unlocked" in fresh)
            if any(mixed) and not all(mixed) and (w.tick%9==0 or "exit_unlocked" in fresh):
                reasons["e2"]=10+len(active)+8*("exit_unlocked" in fresh)
        if len(active)>=3 and w.tick%12==0 and (
                any(w.satiety[i]<32 or w.energy[i]<23 or w.health[i]<w.max_health[i] for i in active)):
            reasons["e3"]=3*int(w.opened)+len(active)+bool(fresh & {"hit","starved","exhausted"})
        if not w.opened and len(active)>=3 and any(w.has_key(i) for i in active):
            if fresh & {"key_acquired","exit_discovered"} or w.tick%15==0:
                reasons["e4"]=sum(mixed)+len(active)+bool(fresh & {"key_acquired","exit_discovered"})
        for stage,priority in reasons.items():
            previous=choices.get(stage)
            priority+=2*sum(w.escaped)+4*int(all(h>0 for h in w.health))
            if previous and previous["priority"]>=priority:
                continue
            choices[stage]=dict(stage=stage,tick=w.tick,priority=priority,active=len(active),
                               alive=sum(h>0 for h in w.health),known=sum(mixed),open=w.opened,
                               health=w.health.copy(),energy=w.energy.copy(),satiety=w.satiety.copy(),
                               pending=len(w.dialogue.queue),state=fingerprint(s),actions=digest(action_chain))
    if through is not None:
        return clones
    return dict(seed=seed,mode=mode,preset=preset,source=source,markers=markers,states=list(choices.values()))


def bank_job(job):
    return prefix(*job)


def build(args):
    start=perf_counter()
    data={}
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for tag,first in SPLITS.items():
            count=args.training if tag=="train" else args.validation
            jobs=[(first+j,args.mode,("strong-night","light","strong-night","farming")[j%4],
                   "a2" if j%6==5 else "a0") for j in range(count)]
            data[tag]=list(pool.map(bank_job,jobs))
            print(args.mode,tag,dict(Counter(s["stage"] for b in data[tag] for s in b["states"])),flush=True)
            save(args.out,dict(version=1,mode=args.mode,splits=data,
                               source_sha={k:sha(v) for k,v in REFERENCES.items()},seconds=perf_counter()-start))


def source_items(bank,split,stages=STAGES):
    return [(parent,state) for parent in bank["splits"][split] for state in parent["states"]
            if state["stage"] in stages]


def resume_state(parent,state):
    key=(parent["seed"],parent["mode"],parent["preset"],parent["source"])
    if key not in CACHED:
        ticks={packet["tick"] for packet in parent["states"]}
        CACHED[key]=prefix(*key,through=max(ticks),targets=ticks)
        if len(CACHED)>24:
            CACHED.popitem(last=False)
    CACHED.move_to_end(key)
    s,actions=CACHED[key][state["tick"]]
    if state["actions"]!=actions or state["state"]!=fingerprint(s):
        raise ValueError("Scenario bank failed deterministic reconstruction")
    return deepcopy(s)


def load_bank(path):
    bank=json.loads(path.read_text(encoding="utf-8"))
    if bank["version"]!=1 or bank["source_sha"]!={k:sha(v) for k,v in REFERENCES.items()}:
        raise ValueError("Scenario sources do not match the available frozen checkpoints")
    return bank


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("b2","b3"),default="b2")
    parser.add_argument("--training",type=int,default=34)
    parser.add_argument("--validation",type=int,default=16)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--out",type=Path,required=True)
    build(parser.parse_args())


if __name__=="__main__":
    main()
