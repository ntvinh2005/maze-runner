"""Paired Hunger-only diagnostics and untouched factorized-policy evaluation."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from .v4_match import save
from .v52_match import verify52
from .v53 import init_worker
from .v591 import CHECKPOINT, ROOT, load_actor, match
from .v591_world import setup591

ARMS=("h0","h1","h2","h3","h4","h5","h6","h6c","h6s")
PANELS={"dev":72_591_000,"test":82_591_000,"calibration":92_591_000}


def run(job):
    arm,size,preset,seed,checkpoint,record,stochastic=job
    started=perf_counter()
    rules=setup591(preset,size,economy="activity-based" if arm=="h0" else "hunger-only",
                   starvation_stride=0 if arm=="h1" else 2,discovery_log=record)
    learner=arm not in ("h0","h1","h2")
    model=None
    cfg={}
    if learner:
        origin=checkpoint.with_suffix(".initial.pt")
        if not origin.is_file():
            origin=ROOT/"actor.initial.pt"
        model,cfg=load_actor(origin if arm=="h3" else checkpoint)
    row,data=match(seed,rules,"born-learned" if learner else "born-c2",record=record,model=model,
                   interval=1 if arm=="h5" else cfg.get("interval",4),
                   temperature=cfg.get("temperature",.55),
                   history={"h6":"none","h6c":"capability","h6s":"shuffle"}.get(arm,"full"),sample=stochastic)
    out=dict(row,arm=arm,size=size,preset=preset,stochastic=stochastic,wall_seconds=perf_counter()-started)
    if record:
        path=ROOT/"recordings"/f"{arm}-{size}-{preset}-{seed}.json"
        assert verify52(data)
        save(path,data)
        out["replay"]=str(path)
    return out


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[(row["size"],row["preset"],row["arm"])].append(row)
    return [{"size":size,"preset":preset,"arm":arm,"games":len(rs),
             "full":sum(r["success"] for r in rs),"escaped":sum(r["escaped"] for r in rs),
             "key_delivery":sum(r["key_delivery"] for r in rs),"deaths":sum(5-r["survived"] for r in rs),
             "starvation_ticks":sum(r["hungry_ticks"] for r in rs),
             "transfers":sum(r["food_transfers"] for r in rs),"food":sum(r["food_consumed"] for r in rs),
             "ticks_per_second":sum(r["ticks"] for r in rs)/sum(r["wall_seconds"] for r in rs)}
            for (size,preset,arm),rs in groups.items()]


def difference(rows,left,right):
    pair=defaultdict(dict)
    for r in rows:
        pair[(r["size"],r["preset"],r["seed"])][r["arm"]]=r["success"]
    delta=np.asarray([int(r[right])-int(r[left]) for r in pair.values() if left in r and right in r])
    if not len(delta):
        return None
    bootstrap=np.random.default_rng(591).choice(delta,(4000,len(delta)),replace=True).mean(1)
    return dict(pairs=len(delta),improved=int((delta>0).sum()),regressed=int((delta<0).sum()),
                delta=float(delta.mean()),interval=list(map(float,np.percentile(bootstrap,[2.5,97.5]))))


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=ARMS,nargs="+",default=["h0","h1","h2"])
    p.add_argument("--size",type=int,nargs="+",default=[17,25])
    p.add_argument("--preset",nargs="+",default=["farming"])
    p.add_argument("--panel",choices=PANELS,default="calibration")
    p.add_argument("--count",type=int,default=4)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--checkpoint",type=Path,default=CHECKPOINT)
    p.add_argument("--record",action="store_true")
    p.add_argument("--sample",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/"calibration.json")
    args=p.parse_args()
    presets=("navigation","needs","farming","light","standard","strong-night","integrated","predator-night")
    jobs=[(a,s,b,PANELS[args.panel]+s*10000+presets.index(b)*100+j,args.checkpoint,args.record,args.sample)
          for s in args.size for b in args.preset for j in range(args.count) for a in args.arm]
    started=perf_counter()
    rows=[]
    pool=ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) if args.workers>1 else None
    try:
        for row in (pool.map(run,jobs) if pool else map(run,jobs)):
            rows.append(row)
            comparisons={a+"→"+b:difference(rows,a,b) for a,b in
                         (("h0","h1"),("h1","h2"),("h3","h4"),("h4","h5"),("h4","h6"))}
            save(args.out,dict(rows=rows,summary=summarize(rows),paired=comparisons,seconds=perf_counter()-started))
            print(row["arm"],row["size"],row["preset"],row["escaped"],row["ticks"],flush=True)
    finally:
        if pool:
            pool.shutdown()


if __name__=="__main__":
    main()
