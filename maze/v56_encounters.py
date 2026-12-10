"""Paired short continuations from authentic Strong-night creature encounters."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from .v4_layout import neighbors
from .v4_match import save
from .v4_world import manhattan
from .v53 import init_worker
from .v55 import actor_for
from .v55_match import rules_for
from .v56 import Mind56, Schedule, Session56

TYPES=("corridor","intersection","dead-end","multiple","staggered","guardian")
ACTOR=None


def install(s,mode):
    if mode=="c0":
        return
    schedule=Schedule.from_rules(s.world.rules)
    for i,old in enumerate(s.minds):
        if i==s.world.saboteur:
            continue
        replacement=Mind56(mode,schedule,record=s.record)
        replacement.__dict__.update(old.__dict__)
        replacement.variant=mode
        s.minds[i]=replacement


def advance(s,model):
    w=s.world
    start=len(w.events)
    actions,_=s.actions(model,None,"learned","scripted",None,"heuristic")
    w.step5(actions)
    events=w.events[start:]
    s.observe(actions,events)
    return events


def available(w):
    out=[]
    for i,pos in enumerate(w.positions):
        if not w.active(i) or w.home(pos):
            continue
        v=w.local[i]
        visible=len(v["threats"])
        pursuing=any(b.target==i and b.state in ("chase","detect") for b in w.creatures)
        near=min((manhattan((0,0),d) for d in v["threats"]),default=12)
        if near>4 and not pursuing:
            continue
        degree=sum(w.edge(pos,q,creature=True) for q in neighbors(pos))
        labels=["corridor" if degree==2 else "intersection" if degree>=3 else "dead-end"]
        if visible>=2:
            labels.append("multiple")
        if w.stagger[i]:
            labels.append("staggered")
        if any(k=="hold" for k,_ in w.tools(i)):
            labels.append("guardian")
        out.append((i,labels,near))
    return out


def choose(seed,desired,model):
    s=Session56(rules_for("b0"),seed,"c0")
    fallback=None
    while not s.world.done:
        options=available(s.world)
        if options:
            precise=[(i,c,d) for i,c,d in options if desired in c]
            if precise:
                i,labels,_=min(precise,key=lambda item:(item[2],item[0]))
                return s,i,labels
            if fallback is None:
                i,labels,_=min(options,key=lambda item:(item[2],item[0]))
                fallback=(deepcopy(s),i,labels)
        advance(s,model)
    return fallback


def continue_for(source,who,mode,model):
    s=deepcopy(source)
    install(s,mode)
    w=s.world
    original=set(w.visited[who])
    start=w.tick
    distance=w.distance[who]
    pre=w.opened
    outside=not w.home(w.positions[who])
    events=[]
    pursuit=0
    seen_pursuit=False
    lost=False
    alive10=None
    for t in range(1,21):
        if w.done:
            if t==10:
                alive10=w.health[who]>0
            continue
        events.extend(advance(s,model))
        is_pursued=any(b.target==who and b.state in ("detect","chase") for b in w.creatures)
        if is_pursued:
            pursuit+=1
            seen_pursuit=True
        elif seen_pursuit and w.health[who]>0:
            lost=True
        if t==10:
            alive10=w.health[who]>0
    hits=sum(e["kind"]=="hit" and e["runner"]==who for e in events)
    m=s.minds[who]
    return dict(tick=start,alive10=alive10,alive20=w.health[who]>0,hits=hits,pursuit=pursuit,
                evasion=lost and w.health[who]>0,walk=w.distance[who]-distance,discovered=len(w.visited[who]-original),
                key_progress=sum(e["kind"] in ("key_discovered","key_acquired","exit_discovered") and e["runner"]==who
                                 for e in events),
                retreat=outside and any(e["kind"]=="return_before_dusk" and e["runner"]==who for e in events),
                unlocked=w.opened and not pre,held=sum(e["kind"]=="hold" and e["runner"]==who for e in events),
                resumed=getattr(m,"resumes",0),tactical=m.tick_stats["evaded_override"])


def worker(job):
    global ACTOR
    seed,desired=job
    if ACTOR is None:
        ACTOR=actor_for()
    selected=choose(seed,desired,ACTOR)
    if selected is None:
        return None
    before,i,labels=selected
    return dict(seed=seed,runner=i,tick=before.world.tick,requested=desired,labels=labels,
                results={m:continue_for(before,i,m,ACTOR) for m in ("c0","c1","c2","static-threat")})


class ForkSession(Session56):
    def __init__(self,rules,seed,mode,fork):
        super().__init__(rules,seed,"c0",record=True)
        self.study=mode
        self.fork=fork

    def actions(self,*args,**kwargs):
        if self.world.tick==self.fork:
            install(self,self.study)
        return super().actions(*args,**kwargs)


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count",type=int,default=36)
    parser.add_argument("--seed",type=int,default=5_964_000)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--audit",type=Path,help="Find authentic multi-creature cases in an already inspected audit")
    args=parser.parse_args()
    start=perf_counter()
    if args.audit:
        source=json.loads(args.audit.read_text(encoding="utf-8"))["rows"]
        cases=[(r["seed"],"multiple") for r in source
               if any(t["visible"]>=2 for d in r["deaths"] for t in d["history"])][:args.count]
    else:
        cases=[(args.seed+i,TYPES[i%len(TYPES)]) for i in range(args.count)]
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        rows=[r for r in pool.map(worker,cases) if r]
    summary={}
    for mode in ("c0","c1","c2","static-threat"):
        measures=[r["results"][mode] for r in rows]
        summary[mode]={k:sum(r[k] for r in measures) for k in measures[0] if k!="tick"}
    save(args.out,dict(rows=rows,summary=summary,seconds=perf_counter()-start,
                       n=len(rows),types=dict(Counter(label for r in rows for label in r["labels"]))))
    print(summary,flush=True)


if __name__=="__main__":
    main()
