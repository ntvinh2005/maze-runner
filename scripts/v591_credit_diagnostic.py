"""Paired simulator branches for diagnosis only. No counterfactual rewards train PPO."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from maze.v53 import init_worker
from maze.v59_world import loyal_reward
from maze.v591 import Session591, load_actor
from maze.v591_overnight import PARENT, ROOT
from maze.v591_panel import atomic_json
from maze.v591_resets import reach_opportunity
from maze.v591_survival import survival_rules

CASES=(("pantry",17,"farming",106_591_000,"pack"),
       ("assistance",31,"light",70100674,"give_food"))


def setup_tail(prefix,model):
    w=prefix.world
    session=Session591(w.rules,w.seed,"born-learned",model=model,sample=True,audit=True)
    session.world=w
    session.rng=prefix.rng
    for before,after in zip(prefix.minds,session.minds):
        after.__dict__.update(before.__dict__)
    return session


def exercise(snapshot,model,actor,tool,force,horizon):
    session=deepcopy(snapshot)
    w=session.world
    start=w.tick
    first_event=len(w.events)
    total=0.
    outcomes={}
    probabilities={}
    for index in range(horizon):
        if w.done:
            break
        actions,_=session.actions(model,None,"learned","scripted",None,"none")
        if not index:
            mind=session.minds[actor]
            legal=w.tools(actor)
            if mind.tool_logp is not None:
                import numpy as np
                probabilities={str(item):float(np.exp(logp)) for item,logp in zip(legal,mind.tool_logp)}
            # Both alternatives consume the same stationary action opportunity.
            # Speech and all teammates' first actions are held fixed.
            actions[actor]=replace(actions[actor],move=0,boost=0,tool=tool if force else 0)
        w.step5(actions)
        r,_=loyal_reward(w,session.before)
        total+=.999**index*r
        if w.tick-start in (12,32,64,horizon) or w.done:
            outcomes[w.tick-start]=dict(alive=sum(h>0 for h in w.health),escaped=sum(w.escaped),
                                         opened=w.opened,discounted_return=total,terminal=w.done)
    events=[e for e in w.events[first_event:] if e["kind"] in ("pack","give_food","eat","recovered",
                                                               "exit_unlocked","escape","eliminated")]
    return dict(horizons=outcomes,events=events,initial_head_probability=probabilities,terminal=w.done)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"credit-diagnostic-published.json")
    p.add_argument("--horizon",type=int,default=96)
    p.add_argument("--family",choices=("pantry","assistance"))
    args=p.parse_args()
    init_worker()
    model,_=load_actor(PARENT)
    rows=[]
    for family,size,preset,seed,kind in CASES:
        if args.family and family!=args.family:
            continue
        start=perf_counter()
        parent,prefix,reached=reach_opportunity(survival_rules(size,preset),seed,start+65,family)
        record=dict(family=family,reached=reached,size=size,preset=preset,seed=seed,prefix=prefix)
        if parent is not None and reached==family:
            snapshot=setup_tail(parent,model)
            w=snapshot.world
            relevant=[(i,j) for i in w.loyal if w.active(i)
                      for j,(k,target) in enumerate(w.tools(i))
                      if k==kind and (kind!="give_food" or w.satiety[target]<50)]
            if relevant:
                actor,tool=relevant[0]
                record.update(actor=actor,recipient=w.tools(actor)[tool][1],
                              matched={k:exercise(snapshot,model,actor,tool,force,args.horizon)
                                       for k,force in (("no-tool",False),(kind,True))})
        rows.append(record|{"wall_seconds":perf_counter()-start})
        atomic_json(args.out,dict(schema=1,checkpoint=str(PARENT),horizon=args.horizon,
                                 estimator="matched forced first tool; frozen autonomous tail",
                                 truncated_return="no terminal bonus and no bootstrap; partial discounted return",
                                 rows=rows))
        print(family,record.get("actor"),reached,round(perf_counter()-start,1),flush=True)


if __name__=="__main__":
    main()
