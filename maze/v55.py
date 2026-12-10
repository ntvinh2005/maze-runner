"""Evaluate and replay matched V5.5 evacuation interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch

from .v4_match import save
from .v521 import TEAM
from .v52_agents import load52
from .v52_match import verify52
from .v53 import init_worker
from .v54_strategy import Policy54
from .v55_match import LABELS, MODES, rules_for, run

ROOT = Path("artifacts/v55")
CHECKPOINT = Path("artifacts/v55-training/evacuation/best.pt")
DEVELOPMENT = 5_863_000
FINAL = 5_871_000
ACTORS = {}


def actor_for(path=None):
    if path is None:
        return load52(TEAM)
    if path not in ACTORS:
        data=torch.load(path,map_location="cpu",weights_only=True)
        if data["version"]!=55 or data["mode"] not in ("b2","b3"):
            raise ValueError("Expected a compatible V5.5 checkpoint")
        model=Policy54().eval()
        model.load_state_dict(data["model"])
        ACTORS[path]=(model,data["mode"])
    return ACTORS[path]


def evaluation_job(job):
    mode,seed,preset,size,extra,checkpoint=job
    if mode=="b4":
        model,effective=actor_for(checkpoint)
    else:
        if "a0" not in ACTORS:
            ACTORS["a0"]=actor_for()
        model,effective=ACTORS["a0"],mode
    rules=rules_for(effective,preset,size,**extra)
    return run(effective,rules,seed,model,policy_label=LABELS[mode])[0]


def aggregate(rows):
    opened=[r for r in rows if r["key_delivery"]]
    failed=[r for r in opened if not r["success"]]
    mean=lambda a: float(np.mean(a)) if len(a) else None
    details=[r["funnel"] for r in rows]
    runner_counts=[len(d["runners"]) for d in details]
    conditional=sum(r["success"] for r in opened)/len(opened) if opened else None
    durations=[r["funnel"]["last_escape"]-r["funnel"]["unlock"] for r in opened
               if r["funnel"]["last_escape"] is not None]
    return dict(episodes=len(rows),opened=len(opened),wins=sum(r["success"] for r in rows),
                conditional=conditional,failed_open_all_alive=sum(r["all_alive"] for r in failed),
                failed_open_pre_death=sum(r["funnel"]["pre_unlock_deaths"]>0 for r in failed),
                failed_open_post_death=sum(r["funnel"]["post_unlock_deaths"]>0 for r in failed),
                alive_at_unlock=mean([r["funnel"]["alive_at_unlock"] for r in opened]),
                known_at_unlock=mean([r["funnel"]["knowledge_at_unlock"] for r in opened]),
                alive=mean([r["survived"] for r in rows]),escaped=mean([r["escaped"] for r in rows]),
                individual_escape=sum(r["escaped"] for r in rows)/sum(runner_counts),
                pre_unlock_deaths=mean([d["pre_unlock_deaths"] for d in details]),
                post_unlock_deaths=mean([d["post_unlock_deaths"] for d in details]),
                escort_duration=mean(durations),late_questions=sum(d["late_questions"] for d in details),
                exit_deliveries=sum(d["exit_deliveries"] for d in details),
                relays=sum(d["relayed_deliveries"] for d in details),
                food_transfers=sum(r["food_transfers"] for r in rows),
                hungry_ticks=mean([r["hungry_ticks"] for r in rows]),
                ration_at_unlock=mean([r["funnel"]["resources_at_unlock"]["rations"] for r in opened]),
                pantry_at_unlock=mean([r["funnel"]["resources_at_unlock"]["pantry"] for r in opened]),
                food_consumed=mean([r["food_consumed"] for r in rows]),
                food_produced=mean([r["food_produced"] for r in rows]),
                missed_meals=mean([d["missed_meals"] for d in details]),
                custody_expired=mean([d["custody_expired"] for d in details]),
                night_lockouts=mean([r["night_lockouts"] for r in rows]),
                waiting=mean([sum(x["waiting_at_exit"] for x in d["runners"]) for d in details]),
                known_ever=sum(x["exit_knowledge"] is not None for d in details for x in d["runners"])/sum(runner_counts),
                route_ever=sum(x["route"] is not None for d in details for x in d["runners"])/sum(runner_counts))


def assess(args):
    start=perf_counter()
    groups={}
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for mode in args.modes:
            rows=list(pool.map(evaluation_job,[(mode,s,args.preset,args.size,{},args.checkpoint)
                          for s in range(args.seed,args.seed+args.count)]))
            totals=aggregate(rows)
            groups[mode]=dict(summary=totals,rows=rows)
            print(mode,totals["opened"],totals["wins"],totals["failed_open_all_alive"],flush=True)
            save(args.out,dict(groups=groups,seconds=perf_counter()-start))


def replay(args):
    mode=args.mode
    if mode=="b4":
        model,effective=actor_for(args.checkpoint)
    else:
        model,effective=actor_for(),mode
    row,data,_=run(effective,rules_for(effective),args.seed,model,record=True,policy_label=LABELS[mode])
    save(args.out,data)
    verify52(json.loads(args.out.read_text(encoding="utf-8")))
    print(mode,args.seed,row["success"],row["escaped"],row["funnel"]["unlock"],flush=True)


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(required=True)
    compare=sub.add_parser("compare")
    compare.add_argument("--modes",nargs="+",choices=(*MODES,"b4"),default=MODES)
    compare.add_argument("--seed",type=int,default=FINAL)
    compare.add_argument("--count",type=int,default=64)
    compare.add_argument("--workers",type=int,default=4)
    compare.add_argument("--size",type=int,default=17)
    compare.add_argument("--preset",default="strong-night")
    compare.set_defaults(func=assess)
    rec=sub.add_parser("replay")
    rec.add_argument("mode",choices=(*MODES,"b4"))
    rec.add_argument("--seed",type=int,required=True)
    rec.set_defaults(func=replay)
    for cmd in (compare,rec):
        cmd.add_argument("--checkpoint",type=Path,default=CHECKPOINT)
        cmd.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.func(args)


if __name__=="__main__":
    main()
