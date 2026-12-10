"""Bounded V4 imitation curriculum, paired evaluation and replay CLI."""
import argparse
from collections import deque
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from .strategic import Strategy
from .train import source_digest
from .v3 import atomic_save, update
from .v4_agents import ROOT_CHECKPOINT, load_v4, transfer_v3
from .v4_match import ADMINS, CHECKPOINTS, RUNNERS, run, save, verify4
from .v4_world import Rules4

VALIDATION = 4_100_000
TEST = 4_200_000
V3 = Path("artifacts/v3/living-72/best.pt")


def settings(size,difficulty="standard",food=False):
    if difficulty=="calm":
        return Rules4(size=size,day_creatures=0,night_creatures=0,food=food)
    if difficulty=="hunt":
        return Rules4(size=size,day_creatures=3,night_creatures=5,food=food)
    return Rules4(size=size,day_creatures=1 if size<=17 else 2,
                  night_creatures=2 if size<=17 else 4,food=food)


def summarize(rows):
    result = {"episodes":len(rows)}
    for key in rows[0]:
        if key!="seed":
            result[key] = float(np.mean([r[key] for r in rows]))
    result["wins"] = sum(r["success"] for r in rows)
    return result


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    has_transfer = args.transfer and V3.exists()
    model = load_v4(args.initial) if args.initial else transfer_v3(V3) if has_transfer else Strategy()
    initial = args.initial or ("V3 contextual weights" if has_transfer else "random")
    opt = torch.optim.Adam(model.parameters(),lr=.0016)
    groups = [deque(maxlen=4096) for _ in range(3)]
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    revision = source_digest()
    start = time.perf_counter()
    val_rules = settings(17,"standard" if args.survival else "calm")
    val_seed = VALIDATION + (10000 if args.survival else 0)
    best = (-1,-1,-1,-1,-1)
    rows = []
    ticks = decisions = updates = 0
    for i in range(args.episodes):
        if i and time.perf_counter()-start>=args.seconds:
            break
        # Stage 1 uses daytime movement and the new mission on small maps.
        if args.survival:
            rules = val_rules if i%4!=0 else replace(val_rules,night_creatures=1)
        elif i < 10:
            rules = replace(settings(17,"calm"),gates=False,budget=0)
        elif best[0]>=.50:
            rules = settings(17,"standard" if best[0]>=.75 and i%3==0 else "calm")
        else:
            rules = val_rules
        learner = model.eval() if i>=8 and i%3 else None
        row,_,examples = run(rules,4_000_000+args.seed*1000+i,"teacher","static",
                             model=learner,collect=True,sampled=True)
        ticks += row["ticks"]
        decisions += len(examples)
        for x,state,label,mask,radio in examples:
            stage = 2 if state[2] else 1 if any(x[:,3]+x[:,4]) else 0
            groups[stage].append((dict(features=x,state=state,teacher=label,radio_mask=mask,radio_teacher=radio),0.))
        if i%4==3 or i+1==args.episodes:
            model.train()
            for _ in range(16):
                sample = [group[j] for group in groups if group for j in rng.integers(len(group),size=56)]
                loss,_ = update(model,opt,sample)
                updates += 1
            val = summarize([run(val_rules,val_seed+j,"trained","static",model=model.eval())[0]
                             for j in range(args.validation)])
            key = (val["success"],val["escaped"],val["unlocked"],val["key_acquired"],-val["ticks"])
            row = dict(episodes=i+1,ticks=ticks,decisions=decisions,updates=updates,
                       loss=loss,validation=val,seconds=time.perf_counter()-start)
            payload = dict(world_version=4,model=model.state_dict(),optimizer=opt.state_dict(),stats=row,
                           seed=args.seed,source=revision,initial=initial,validation_rules=asdict(val_rules))
            if key>best:
                best=key
                atomic_save(out/"best.pt",payload)
            atomic_save(out/"last.pt",payload)
            rows.append(row)
            save(out/"run.json",dict(seed=args.seed,initial=initial,source=revision,result=rows))
            print(row,flush=True)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    fitting = sub.add_parser("train")
    fitting.add_argument("--episodes",type=int,default=48)
    fitting.add_argument("--seconds",type=float,default=180)
    fitting.add_argument("--validation",type=int,default=8)
    fitting.add_argument("--seed",type=int,default=44)
    fitting.add_argument("--transfer",action="store_true")
    fitting.add_argument("--initial")
    fitting.add_argument("--survival",action="store_true")
    fitting.add_argument("--out",default=str(Path(ROOT_CHECKPOINT).parent))
    verify = sub.add_parser("verify")
    verify.add_argument("file",type=Path)
    for cmd in (sub.add_parser("match"),sub.add_parser("evaluate")):
        cmd.add_argument("--size",type=int,choices=[13,17,25,31],default=31)
        cmd.add_argument("--difficulty",choices=("calm","standard","hunt"),default="standard")
        cmd.add_argument("--runner",choices=RUNNERS,default="teacher")
        cmd.add_argument("--admin",choices=ADMINS,default="random")
        cmd.add_argument("--seed",type=int,default=TEST)
        cmd.add_argument("--checkpoint")
        cmd.add_argument("--count",type=int,default=8)
        cmd.add_argument("--food",action="store_true")
        cmd.add_argument("--no-gates",action="store_true")
        cmd.add_argument("--out",required=True)
    args = parser.parse_args()
    if args.command=="train":
        train(args)
    elif args.command=="verify":
        verify4(json.loads(args.file.read_text(encoding="utf8")))
        print("Reconstructed V4 replay")
    else:
        rules = replace(settings(args.size,args.difficulty,args.food),gates=not args.no_gates)
        checkpoint = args.checkpoint or CHECKPOINTS.get(args.runner)
        model = load_v4(checkpoint) if args.runner in CHECKPOINTS else None
        if args.command=="match":
            row,replay,_ = run(rules,args.seed,args.runner,args.admin,record=True,model=model)
            save(args.out,replay)
            print(row)
        else:
            start = time.perf_counter()
            rows = [run(rules,args.seed+i,args.runner,args.admin,model=model)[0] for i in range(args.count)]
            summary = summarize(rows)
            save(args.out,dict(summary=summary,rows=rows,rules=asdict(rules),runner=args.runner,admin=args.admin,
                               checkpoint=checkpoint if model else None,seconds=time.perf_counter()-start))
            print(summary)


if __name__=="__main__":
    main()
