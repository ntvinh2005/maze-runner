"""Independent matched development panel for continued Born to Learn runs."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .v521 import TEAM as C2_CHECKPOINT
from .v53 import init_worker
from .v591 import ROOT, load_actor, match
from .v591_world import setup591

BASE=105_591_000
STRATA=((17,"farming",8),(25,"farming",8),(31,"farming",8),(25,"light",4),(31,"light",4))
ARMS={"c2":C2_CHECKPOINT,"initial":ROOT/"actor.initial.pt","25k":ROOT/"actor.25000.pt",
      "50k":ROOT/"actor.50000.pt","100k":ROOT/"actor.100000.pt",
      "250k":ROOT/"continuation/stage-b.250000.pt"}


def panel():
    return [{"seed":BASE+1000*k+113*j,"size":size,"preset":preset}
            for k,(size,preset,n) in enumerate(STRATA) for j in range(n)]


def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    work=path.with_suffix(".tmp")
    work.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    work.replace(path)


def measure(arm,mode,scenario):
    started=perf_counter()
    size,preset,seed=(scenario[x] for x in ("size","preset","seed"))
    model,settings=load_actor(ARMS[arm]) if arm!="c2" else (None,{})
    row,_=match(seed,setup591(preset,size),"born-c2" if arm=="c2" else "born-learned",
                model=model,interval=settings.get("interval",4),temperature=settings.get("temperature",.55),
                audit=True,sample=mode=="sampled")
    return dict(row,arm=arm,mode=mode,size=size,preset=preset,wall_seconds=perf_counter()-started)


def row_key(r):
    return r["arm"],r["mode"],r["seed"]


def summary(rows):
    buckets=defaultdict(list)
    for row in rows:
        buckets[(row["arm"],row["mode"],row["size"],row["preset"])].append(row)
    return [dict(arm=a,mode=m,size=s,preset=p,episodes=len(rr),
                 full_escapes=sum(r["success"] for r in rr),individual_escapes=sum(r["escaped"] for r in rr),
                 deliveries=sum(r["key_delivery"] for r in rr),deaths=sum(5-r["survived"] for r in rr),
                 starvation_ticks=sum(r["hungry_ticks"] for r in rr),
                 active_ticks=sum(r["active_ticks"] for r in rr),
                 packs=sum(r["executed"].get("pack",0) for r in rr),
                 food_transfers=sum(r["executed"].get("give_food",0) for r in rr),
                 board_reads=sum(r["executed"].get("board_read",0) for r in rr),
                 board_publishes=sum(r["executed"].get("board_publish",0) for r in rr),
                 delivered_speech=sum(r["speech_delivered"] for r in rr),
                 accepted_commitments=sum(r["acceptance"] for r in rr),
                 actual_completed_plans=sum(r["plans"] for r in rr),
                 mean_coverage=sum(r["coverage"] for r in rr)/len(rr))
            for (a,m,s,p),rr in sorted(buckets.items())]


def paired(rows):
    ref={r["seed"]:r for r in rows if r["arm"]=="c2"}
    results=[]
    for arm,mode in sorted({(r["arm"],r["mode"]) for r in rows if r["arm"]!="c2"}):
        pair=[(ref[r["seed"]],r) for r in rows if r["arm"]==arm and r["mode"]==mode and r["seed"] in ref]
        if not pair:
            continue
        delta=np.array([int(b["success"])-int(a["success"]) for a,b in pair])
        bootstrap=np.random.default_rng(591).choice(delta,(4000,len(delta)),replace=True).mean(1)
        results.append(dict(arm=arm,mode=mode,count=len(pair),mean=float(delta.mean()),
                            interval=np.percentile(bootstrap,[2.5,97.5]).tolist(),
                            improved=int((delta==1).sum()),regressed=int((delta==-1).sum())))
    return results


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm",choices=ARMS,nargs="+",default=["c2","initial","25k","50k"])
    cli.add_argument("--out",type=Path,default=ROOT/"continuation/dev-expanded.json")
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--limit",type=int,help="Maximum new evaluation jobs in this invocation")
    args=cli.parse_args()
    init_worker()
    scenarios=panel()
    if args.out.exists():
        previous=json.loads(args.out.read_text(encoding="utf-8"))
        if previous["scenarios"]!=scenarios:
            raise ValueError("Existing panel has different seeds or physical strata")
        rows=previous["rows"]
        policies=previous["policies"]
    else:
        rows=[]
        policies={}
    for arm in args.arm:
        file=ARMS[arm]
        digest=sha256(file.read_bytes()).hexdigest()
        if arm in policies and policies[arm]["sha256"]!=digest:
            raise ValueError(f"Checkpoint changed for resumed development arm {arm}")
        policies[arm]={"checkpoint":str(file),"sha256":digest}
    seen={row_key(r) for r in rows}
    if len(seen)!=len(rows):
        raise ValueError("Development results have duplicate scenario jobs")
    jobs=[(a,mode,case) for case in scenarios for a in args.arm
          for mode in (("greedy",) if a=="c2" else ("greedy","sampled"))
          if (a,mode,case["seed"]) not in seen]
    if args.limit is not None:
        jobs=jobs[:args.limit]
    start=perf_counter()
    prior=previous.get("seconds",0) if args.out.exists() else 0
    def persist():
        ordered=sorted(rows,key=row_key)
        atomic_json(args.out,dict(schema=1,scenarios=scenarios,policies=policies,
                                  physics="hunger-only / starvation stride 2 / static / board enabled",
                                  rows=ordered,summary=summary(ordered),paired=paired(ordered),
                                  seconds=prior+perf_counter()-start))
    persist()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) as workers:
        pending=[workers.submit(measure,*job) for job in jobs]
        for i,completed in enumerate(as_completed(pending),1):
            row=completed.result()
            rows.append(row)
            persist()
            print(i,len(jobs),row["arm"],row["mode"],row["size"],row["preset"],row["escaped"],flush=True)


if __name__=="__main__":
    main()
