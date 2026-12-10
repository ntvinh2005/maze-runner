"""Matched controls for creatures, cooperation and the hidden-role feasibility gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .v4_match import save
from .v521 import FOCUSED,TEAM,matrix,recovery_config
from .v5_bench import information_fixture
from .v5_world import Action
from .v52_agents import Mind52,load52
from .v52_match import Session52,setup
from .v53 import aggregate,init_worker,snapshot


def measure(args):
    if args.task=="reproduce":
        reproduce(args)
        return
    if args.task=="information":
        save(args.out,information(args.seed,args.count,load52(args.runner)))
        return
    weights=snapshot(load52(args.runner))
    start=perf_counter()
    groups={}
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        if args.task=="predators":
            cases=[(f"{mode}/{policy}",net,setup(17,"strong-night",economy="balanced",predator=mode,
                                                 measure_creatures=True),"scripted")
                   for mode in ("classic","coverage","branches","burst","combined")
                   for policy,net in (("teacher",None),("frozen",weights))]
            cases.extend((f"{mode}/{policy}",net,setup(17,"strong-night",economy="balanced",predator="burst",
                                                       predator_cooldown=16,measure_creatures=True),"scripted")
                         for mode in ("burst-16",) for policy,net in (("teacher",None),("frozen",weights)))
            opponent=None
        elif args.task=="warden":
            rules=setup(args.size,args.preset,"hidden",economy="balanced",access_keys=2)
            cases=[(warden,weights,rules,warden) for warden in ("mimic","passive","random","scripted")]
            all_loyal=setup(args.size,args.preset,"specialized",economy="balanced",access_keys=2)
            cases.append(("all-loyal",weights,all_loyal,"scripted"))
            opponent=snapshot(load52(args.warden)) if args.warden else None
            if opponent is not None:
                cases.append(("learned",weights,rules,"learned"))
        else:
            cases=[(name,weights,setup(args.size,args.preset,economy="balanced",**options),"scripted")
                   for name,options in (("full",{}),("silence",{"communication":False}),
                                        ("no-specialists",{"capabilities":False}))]
            opponent=None
        for name,net,rules,warden in cases:
            stats,rows=aggregate(pool,net,rules,range(args.seed,args.seed+args.count),
                                 opponent=opponent,warden=warden)
            groups[name]=dict(rules=asdict(rules),summary=stats,rows=rows)
            print(name,stats["wins"],stats["episodes"],stats["survived"],stats["saboteur_win"],flush=True)
    save(args.out,dict(groups=groups,seconds=perf_counter()-start,runner=str(args.runner),seed=args.seed))


def reproduce(args):
    start=perf_counter()
    model=load52(TEAM)
    weights=snapshot(model)
    cases=matrix(load52(FOCUSED),recovery_config("rebalanced"),5_720_000,8)
    groups={"recovery":{case:sum(r["success"] for r in rows) for case,rows in cases.items()}}
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for preset in ("farming","light","standard","strong-night"):
            rules=setup(17,preset,economy="balanced")
            stats,rows=aggregate(pool,weights,rules,range(5_750_000,5_750_008))
            groups[preset]=dict(summary=stats,rows=rows)
        rules=setup(17,"farming","hidden",economy="balanced",access_keys=2,days=3)
        stats,rows=aggregate(pool,None,rules,range(5_760_250,5_760_262))
        groups["hidden"]=dict(summary=stats,rows=rows)
    save(args.out,dict(groups=groups,seconds=perf_counter()-start,
                       revision="452eaa790245de8154b9e205798f8e4e07b7aae9"))


def information(seed,count,model):
    rows=[]
    rules=setup(17,"farming",economy="balanced",days=2)
    for j in range(count*10):
        scenario=seed+j
        fixture=information_fixture(scenario,Session52(rules,scenario).world)
        if fixture is None:
            continue
        world,receiver,scout=fixture
        result={}
        for label in ("delivered","silence"):
            w=deepcopy(world)
            recipient=Mind52()
            rng=np.random.default_rng([scenario,17])
            initial=[Action() for _ in w.positions]
            if label=="delivered":
                talk=next(i for i,m in enumerate(w.dialogue.offers(w,scout)) if m.kind=="KEY_FOUND")
                initial[scout]=Action(speak=talk)
            w.step5(initial)
            first=None
            for _ in range(9):
                actions=[Action() for _ in w.positions]
                move,*_=recipient.decide(w.local[receiver],w.dialogue.offers(w,receiver),
                                          w.tools(receiver),[],model,None,rng)
                actions[receiver]=move
                if first is None:
                    first=move.move
                w.step5(actions)
                if w.has_key(receiver):
                    break
            result[label]=dict(acquired=w.has_key(receiver),first_move=first,ticks=w.tick)
        rows.append(dict(seed=scenario,**result))
        if len(rows)==count:
            break
    return dict(rows=rows,episodes=len(rows),success={label:sum(r[label]["acquired"] for r in rows)
                                                       for label in ("delivered","silence")},
                changed_first_move=sum(r["delivered"]["first_move"]!=r["silence"]["first_move"] for r in rows),
                sender="scripted legal message",receiver="learned V5.2 strategy")


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("predators","warden","cooperation","information","reproduce"))
    parser.add_argument("--runner",type=Path,default=TEAM)
    parser.add_argument("--warden",type=Path)
    parser.add_argument("--seed",type=int,default=5_820_000)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--count",type=int,default=12)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--size",type=int,default=17,choices=(13,17,25,31))
    parser.add_argument("--preset",default="light")
    args=parser.parse_args()
    if args.count<1:
        parser.error("--count must be positive")
    measure(args)


if __name__=="__main__":
    main()
