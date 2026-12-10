"""Bounded paired simulator experiments for macro decisions and Administrator ranking."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .v4_match import save
from .v52_match import play
from .v53 import init_worker
from .v55 import actor_for
from .v57 import ADMIN, ROOT, TEAM, ScriptedMacro, Session57, match
from .v57_admin import features as admin_features, geometry_index, historical_index, timed_index
from .v57_agents import candidates, features
from .v57_world import setup57

MODEL=None
SKILL_WINDOW=12
OPPONENTS=("static","random","geometry57","timed57","historical57","ranking57")


def actor():
    global MODEL
    if MODEL is None:
        MODEL=actor_for()
    return MODEL


def step(session):
    w=session.world
    w.advance_admin()
    actions,_=session.actions(actor(),None,"learned","mimic",None,"heuristic")
    w.step5(actions)


def advance(session,tick):
    while not session.world.done and session.world.tick<tick:
        step(session)


def macro_outcome(source,i,choice):
    branch=deepcopy(source)
    mind=branch.minds[i]
    w=branch.world
    start=w.tick
    first=len(w.events)
    mind.forced=choice
    step(branch)
    mind.forced=None
    # Continuations use the disclosed information-matched control.
    # The specific actor cannot rescue an independent decision by opening an
    # unrelated negotiation in this short comparison.
    mind.scorer=QuietContinuation()
    advance(branch,start+SKILL_WINDOW)
    events=[e for e in w.events[first:] if e.get("runner")==i]
    related={e.get("task_id") for e in events if e.get("task")==choice.task
             and e["kind"]=="speech" and e["tick"]==start}
    related.update(p["id"] for p in source.world.local[i]["local_tasks"]
                   if p["kind"]==choice.task and p["target"]==choice.cell)
    completes={e["task_id"] for e in w.events[first:] if e["kind"]=="task_complete"
               and (e["runner"]==i or e["peer"]==i)}
    useful=len(completes & related)
    damage=sum(e["kind"]=="hit" for e in events)
    terminal=(w.health[i]<=0)*2.
    coverage=len(w.visited[i]-source.world.visited[i])
    transfer=next((e for e in events if e["kind"]=="give_food" and e["receiver"]==choice.peer),None)
    recovered=bool(transfer and any(e["kind"]=="recovered" and e["runner"]==choice.peer and
                                    e["tick"]>=transfer["tick"] for e in w.events[first:]))
    resources=sum(e["kind"]=="give_food" for e in events)+sum(
        e["kind"]=="pack" for e in events)*int(w.outside[i]>source.world.outside[i])
    cost=.035*(choice.speak is not None)
    benefit=useful*.85+.25*resources+.3*recovered+.024*min(12,coverage)-.25*damage-terminal-cost
    return benefit,w.tick-start,dict(completed=useful,resources=resources,coverage=coverage,damage=damage)


class QuietContinuation(ScriptedMacro):
    def choose(self,v,messages):
        options=[c for c in candidates(v,messages) if c.action!="TASK_PROPOSAL"]
        return max(options,key=lambda c:{"continue":3,"TASK_ACCEPT":2,"independent":1}.get(c.action,0))


def macro_probe(seed):
    rng=np.random.default_rng([seed,57])
    rules=setup57("farming" if seed%2 else "light",dynamic=False)
    source=Session57(rules,seed,ScriptedMacro())
    rows=[]
    ticks=0
    for t in (0,3+seed%5,14+seed%9,32+seed%8):
        advance(source,t)
        w=source.world
        available=[]
        for i,v in enumerate(w.local):
            if v is not None:
                choices=candidates(v,source.offers(w,i))
                if len(choices)>1:
                    available.append((i,choices))
        if not available:
            continue
        i,choices=available[int(rng.integers(len(available)))]
        if len(choices)>6:
            choices=[choices[0],*[choices[j] for j in sorted(rng.choice(
                np.arange(1,len(choices)),5,replace=False))]]
        fork=[macro_outcome(source,i,c) for c in choices]
        ticks+=sum(run[1] for run in fork)
        origin=features(w.local[i],choices[0])
        rows.append(dict(tick=t,actor=i,actions=[c.action for c in choices],
                         tasks=[c.task for c in choices],
                         features=[(features(w.local[i],c)-origin).tolist() for c in choices],
                         returns=[run[0] for run in fork],events=[run[2] for run in fork]))
    return dict(seed=seed,ticks=ticks+source.world.tick,states=rows)


def admin_probe(seed,budget):
    rules=setup57("farming" if seed%2 else "navigation",budget=budget)
    session=Session57(rules,seed)
    w=session.world
    advance(session,14*(seed%3))
    if w.done or not w.opportunity:
        return dict(seed=seed,budget=budget,eligible=False)
    legal=w.options()
    if len(legal)<2:
        return dict(seed=seed,budget=budget,eligible=False)
    rows=admin_features(w,legal)
    rng=np.random.default_rng([seed,5701])
    policies=dict(static=0,random=int(rng.integers(len(legal))),geometry57=geometry_index(rows),
                  timed57=timed_index(rows),historical57=historical_index(w,legal))
    indexes=sorted(set(policies.values()) | set(map(int,rng.choice(
        np.arange(1,len(legal)),min(4,len(legal)-1),replace=False))))
    outcomes={}
    for i in indexes:
        branch=deepcopy(session)
        branch.world.edit(legal[i],legal)
        result,_,_=play(rules,seed,"learned",model=actor(),session=branch)
        outcomes[str(i)]={key:result[key] for key in ("success","survived","escaped","admin_return",
                                                       "edit_cost","key_delivery","ticks")}
    first=outcomes["0"]
    # The terminal win dominates delay and partial progress in the proxy.
    returns={i:r["admin_return"]+.13*(first["escaped"]-r["escaped"])+
             .08*int(first["key_delivery"] and not r["key_delivery"])+
             .15*(r["ticks"]-first["ticks"])/rules.horizon for i,r in outcomes.items()}
    return dict(seed=seed,budget=budget,eligible=True,tick=w.tick,policies=policies,opportunities=len(legal)-1,
                search=dict(w.admin_search),tested=len(outcomes)-1,features=rows.tolist(),
                outcomes=outcomes,returns=returns)


def fit(xs,ys):
    x=torch.tensor(np.asarray(xs),dtype=torch.float64)
    y=torch.tensor(ys,dtype=torch.float64)
    return torch.linalg.solve(x.T@x+torch.eye(x.shape[1],dtype=x.dtype)*.55,x.T@y).tolist()


def skill_validation(groups,weights):
    differences=[]
    accuracy=Counter()
    for group in groups:
        for state in group["states"]:
            selected=int((np.asarray(state["features"])@weights).argmax())
            target=np.asarray(state["returns"])
            differences.append(float(target[selected]-target[0]))
            accuracy["learned_complete"]+=state["events"][selected]["completed"]
            accuracy["control_complete"]+=state["events"][0]["completed"]
            accuracy["learned_better"]+=int(target[selected]>target[0]+1e-8)
            accuracy["learned_worse"]+=int(target[selected]<target[0]-1e-8)
            accuracy["selected_"+state["actions"][selected]]+=1
    return dict(states=len(differences),mean_paired_delta=float(np.mean(differences)) if differences else 0,
                **dict(accuracy))


def work(job):
    track,seed,*opts=job
    if track=="macro":
        return macro_probe(seed)
    if track=="admin":
        return admin_probe(seed,*opts)
    runner,preset,budget,opponent,dynamic=opts
    return match(seed,setup57(preset,budget=budget,dynamic=dynamic),actor(),runner=runner,admin=opponent)[0]


def main():
    init_worker()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("track",choices=("macro","admin","evaluate"))
    cli.add_argument("--seed",type=int,required=True)
    cli.add_argument("--count",type=int,default=30)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--budget",type=int,choices=[3,6,8],default=6)
    cli.add_argument("--legacy",action="store_true")
    cli.add_argument("--runner",nargs="+",default=["control57"])
    cli.add_argument("--preset",nargs="+",default=["farming"])
    cli.add_argument("--admin",nargs="+",default=["static"])
    cli.add_argument("--seconds",type=float,default=600)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    started=perf_counter()
    if args.track=="evaluate":
        jobs=[("match",seed,r,p,args.budget,a,not args.legacy) for r in args.runner for p in args.preset
              for a in args.admin for seed in range(args.seed,args.seed+args.count)]
    else:
        jobs=[(args.track,seed,*([args.budget] if args.track=="admin" else []))
              for seed in range(args.seed,args.seed+args.count)]
    previous=json.loads(args.out.read_text(encoding="utf-8")) if args.resume else {}
    rows=previous.get("rows",[])
    if any(list(jobs[i])!=r["job"] for i,r in enumerate(rows)):
        cli.error("Resume arguments must match the existing experiment")
    def persist(**extra):
        temporary=args.out.with_suffix(".tmp")
        elapsed=previous.get("seconds",0)+perf_counter()-started
        save(temporary,dict(track=args.track,rows=rows,seconds=elapsed,**extra))
        temporary.replace(args.out)
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for first in range(len(rows),len(jobs),args.workers):
            if perf_counter()-started>=args.seconds:
                break
            group=jobs[first:first+args.workers]
            for job,row in zip(group,pool.map(work,group)):
                rows.append(dict(row,job=list(job)))
            if len(rows)%20<args.workers:
                persist()
                print(args.track,len(rows),len(jobs),flush=True)
    if args.track=="evaluate":
        metrics={}
        for row in rows:
            name="/".join(row["job"][2:4]+[row["job"][5]])
            summary=metrics.setdefault(name,Counter())
            for key in ("success","survived","escaped","key_delivery","plans","acceptance","food_transfers",
                        "shift","cancelled","admin_return","transitions","ticks","seconds"):
                summary[key]+=row[key]
            summary["count"]+=1
        persist(summary=metrics)
        print(metrics,flush=True)
        return
    if args.track=="macro":
        train=[r for r in rows if r["seed"]%5!=0]
        validation=[r for r in rows if r["seed"]%5==0]
        pairs=[(x,r-s["returns"][0]) for group in train for s in group["states"]
               for x,r in zip(s["features"][1:],s["returns"][1:])]
        weights=fit(*zip(*pairs))
        metrics=skill_validation(validation,weights)
        metrics.update(ticks=sum(r["ticks"] for r in rows),training_pairs=len(pairs),optimizer_updates=1,
                       train_states=sum(len(r["states"]) for r in train))
        path=args.model or TEAM
    else:
        train=[r for r in rows if r["eligible"] and r["seed"]%5!=0]
        validation=[r for r in rows if r["eligible"] and r["seed"]%5==0]
        pairs=[(r["features"][int(j)],score-r["returns"]["0"])
               for r in train for j,score in r["returns"].items() if j!="0"]
        weights=fit(*zip(*pairs))
        metrics=dict(optimizer_updates=1,training_pairs=len(pairs),validation_states=len(validation),
                     opportunities=sum(r["opportunities"] for r in train),
                     tested=sum(r["tested"] for r in rows if r["eligible"]))
        path=args.model or ADMIN
    if args.model is not None or not path.exists():
        save(path,dict(weights=weights,track=args.track,seed=args.seed,count=len(rows),metrics=metrics))
    persist(summary=metrics)
    print(metrics,flush=True)


if __name__=="__main__":
    main()
