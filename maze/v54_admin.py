"""Paired legal-edit probes with timed, multi-key candidate ranking."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .v4_layout import earliest, flood
from .v4_match import choose_admin, save
from .v521 import TEAM
from .v52_match import Session52, play, setup
from .v53 import init_worker
from .v53_admin import ADMIN_PATH, AdminController, admin_rows, load_admin, teacher_index
from .v52_agents import load52

MODELS = {}


def timed_routes(w, board):
    live = [(i,p) for i,p in enumerate(w.positions) if w.active(i)]
    t, horizon = w.tick,w.rules.horizon
    exit_at = w.layout.exit
    home_at = (w.rules.size//2,)*2
    arrivals = [earliest(board,p,t,w.rules,w.gate_edges)[0] for _,p in live]
    fallback = horizon+w.rules.ticks
    key_times = []
    for key in (w.keys if hasattr(w,"keys") and not w.opened else []):
        if key.carrier is not None:
            route = next((a.get(exit_at,fallback) for (i,_),a in zip(live,arrivals) if i==key.carrier),fallback)
        else:
            q = key.cell
            takeover = min(a.get(q,fallback) for a in arrivals)
            route = earliest(board,q,takeover,w.rules,w.gate_edges,exit_at)[0].get(exit_at,fallback)
        key_times.append(route)
    key_times = sorted(key_times) or [min(a.get(exit_at,fallback) for a in arrivals)]
    static_exit = flood(board,exit_at)
    direct = [a.get(exit_at,fallback) for a in arrivals]
    home = [a.get(home_at,fallback) for a in arrivals]
    waits = [max(0,e-t-static_exit[p]) for e,(_,p) in zip(direct,live)]
    return np.asarray([min(key_times)-t,max(key_times)-t,min(direct)-t,np.mean(direct)-t,max(direct)-t,
                       min(home)-t,np.mean(home)-t,np.mean(waits),horizon-max(direct)],np.float32)/w.rules.size


def features(w, legal):
    baseline = timed_routes(w,w.board)
    physical = np.asarray([w.tick%w.rules.ticks/w.rules.ticks,
                          max(0,w.rules.daylight-w.tick%w.rules.ticks)/w.rules.ticks,
                          (w.rules.horizon-w.tick)/w.rules.horizon,
                          sum(b.state=="CHASE" for b in w.creatures)/max(1,len(w.creatures)),
                          len(w.creatures)/8,
                          sum(w.home(p) for p in w.positions)/len(w.positions)],np.float32)
    rows = np.zeros((len(legal),len(physical)+2*len(baseline)),np.float32)
    rows[:,:len(physical)] = physical
    rows[:,len(physical):len(physical)+len(baseline)] = baseline
    for j,pair in enumerate(legal[1:],1):
        after = w.board.copy()
        a,b = pair
        after[a],after[b] = 1,0
        rows[j,-len(baseline):] = timed_routes(w,after)-baseline
    return np.concatenate((admin_rows(w,legal),rows),axis=-1)


def fixture(seed):
    rules = setup(17,"farming","hidden",economy="balanced",training_modules=True,access_keys=2)
    session = Session52(rules,seed)
    w = session.world
    # Match state, actor memories, delivery queues, and all simulator/actor RNG states.
    while not w.done:
        if w.opportunity and w.tick>=w.rules.daylight:
            legal = w.options()
            if len(legal)>1:
                return session,legal
        actions,_ = session.actions(MODELS["runner"],None,"learned","mimic",None,"heuristic")
        w.step5(actions)
    return None,None


def probe(seed):
    if not MODELS:
        MODELS["runner"] = load52(TEAM)
        MODELS["administrator"] = AdminController(load_admin(ADMIN_PATH))
    session,legal = fixture(seed)
    if session is None:
        return dict(seed=seed,eligible=False)
    w = session.world
    rng = np.random.default_rng([seed,54])
    rows = features(w,legal)
    geometry=teacher_index(rows)
    legal_indexes=np.arange(1,len(legal))
    baseline = dict(static=0,random=int(rng.integers(len(legal))),
                    random_edit=int(rng.choice(legal_indexes)),geometry=geometry,
                    delay=choose_admin(w,legal,"delay",deepcopy(rng),None),
                    ppo=MODELS["administrator"](w,legal,deepcopy(rng)))
    sampled=map(int,rng.choice(legal_indexes,size=min(3,len(legal_indexes)),replace=False))
    indexes=sorted(set(baseline.values())|set(sampled))
    outcomes={}
    for j in indexes:
        branch=deepcopy(session)
        branch.world.edit(legal[j],legal)
        row,_,_=play(w.rules,seed,"learned","static","mimic",model=MODELS["runner"],session=branch)
        outcomes[j]={k:row[k] for k in ("success","survived","escaped","ticks","key_delivery","admin_return","edit_cost")}
    return dict(seed=seed,eligible=True,tick=w.tick,opportunities=len(legal),
                outcomes=outcomes,choices=baseline,features=rows.tolist())


def fit(rows, timed):
    comparisons=[]
    targets=[]
    for row in rows:
        for j,outcome in row["outcomes"].items():
            if j:
                x = np.asarray(row["features"][j])-row["features"][0]
                comparisons.append(x if timed else x[:23])
                targets.append(outcome["admin_return"]-row["outcomes"][0]["admin_return"])
    x,y = torch.tensor(np.asarray(comparisons),dtype=torch.float64),torch.tensor(targets,dtype=torch.float64)
    n = x.shape[1]
    return torch.linalg.solve(x.T@x+torch.eye(n,dtype=x.dtype)*.7,x.T@y).numpy()


def evaluate(rows, rankers):
    totals = {}
    for row in rows:
        choices=dict(row["choices"])
        for name,weights in rankers.items():
            candidates=list(row["outcomes"])
            x=np.asarray(row["features"])[candidates,:len(weights)]-row["features"][0][:len(weights)]
            choices[name]=candidates[int(np.argmax(np.sum(x*weights,axis=1)))]
        row["tested_choices"]=choices
        for k,j in choices.items():
            totals.setdefault(k,[]).append(row["outcomes"][j])
    return {k:dict(n=len(outcomes),prevent=sum(not r["success"] for r in outcomes),
                   return_=float(np.mean([r["admin_return"] for r in outcomes])),
                   edits=sum(r["edit_cost"]>0 for r in outcomes),
                   escapes=float(np.mean([r["escaped"] for r in outcomes])))
            for k,outcomes in totals.items()}


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count",type=int,default=24)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    start=perf_counter()
    training, validation = [], []
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for first,results in ((5_845_000,training),(5_846_000,validation)):
            for row in pool.map(probe,range(first,first+args.count)):
                results.append(row)
                if len(results)%4==0 or len(results)==args.count:
                    save(args.out.with_suffix(".partial.json"),dict(training=training,validation=validation))
                    print(first,len(results),flush=True)
    a=[row for row in training if row["eligible"]]
    b=[row for row in validation if row["eligible"]]
    rankers={"static_geometry_ranker":fit(a,False),"timed_route_ranker":fit(a,True)}
    result = evaluate(b,rankers)
    beneficial = sum(out["admin_return"]>row["outcomes"][0]["admin_return"] for row in b
                     for j,out in row["outcomes"].items() if j)
    result_file=dict(training=training,validation=validation,comparison=result,beneficial_edits=beneficial,
                     available_edits=sum(len(r["outcomes"])-1 for r in b),
                     candidate_panel="Controls and up to three uniformly sampled legal edits per decision",
                     rankers={k:w.tolist() for k,w in rankers.items()},seconds=perf_counter()-start)
    save(args.out,result_file)
    print(result,flush=True)


if __name__=="__main__":
    main()
