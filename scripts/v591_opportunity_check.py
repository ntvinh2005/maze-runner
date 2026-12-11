"""Audit reachable reset opportunities without teaching an action sequence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v53 import init_worker
from maze.v591 import ROOT
from maze.v591_panel import atomic_json
from maze.v591_train import rollout


def run(args):
    return rollout(args)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,default=ROOT/"actor.50000.pt")
    cli.add_argument("--out",type=Path,default=ROOT/"continuation/opportunity-probe.json")
    cli.add_argument("--workers",type=int,default=2)
    args=cli.parse_args()
    init_worker()
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    config=dict(state["config"],stage="b",limit=48)
    deadline=perf_counter()+1100
    inputs=[((106_591_000+j,size,preset),state["actor"],config,deadline,target)
            for j,(size,preset,target) in enumerate((
                (17,"farming","pantry"),(25,"farming","pantry"),
                (25,"farming","assistance"),(31,"farming","assistance"),
                (25,"light","commitment"),(31,"light","commitment")))]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) as workers:
        for result in workers.map(run,inputs):
            row={k:v for k,v in result.items() if k not in ("states","rewards","samples")}
            row["reward"]=float(result["rewards"].sum())
            rows.append(row)
            atomic_json(args.out,dict(checkpoint=str(args.checkpoint),ticks=state["ticks"],rows=rows))
            print(row["requested_reset"],row["reset"],row["prefix_ticks"],row["executed"],flush=True)


if __name__=="__main__":
    main()
