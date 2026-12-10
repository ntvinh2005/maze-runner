"""Reproduce the legacy Administrator rollout and audit its actual action choices."""
import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

from .evaluate import episode, write_json
from .strategic import StrategicTeam
from .train import Training, gae, load_policy, optimize
from .v3 import load_model
from .world import Rules
import json


def distribution(values):
    if not values:
        return dict(n=0)
    a = np.asarray(values,dtype=float)
    return dict(n=len(a),mean=float(a.mean()),q10=float(np.quantile(a,.1)),
                median=float(np.median(a)),q90=float(np.quantile(a,.9)))


def audit_trace(trace):
    eligible = [r for r in trace if r["legal"]>1]
    counts = Counter(r["legal"] for r in trace)
    entropy = [-sum(p*np.log(p) for p in r["probabilities"] if p) for r in eligible if r["probabilities"]]
    return dict(opportunities=len(trace),eligible=len(eligible),counts=dict(counts),
                noop=sum(r["action"]==0 for r in trace),edits=sum(r["action"]!=0 for r in trace),
                eligible_edits=sum(r["action"]!=0 for r in eligible),
                eligible_noop_probability=distribution([r["probabilities"][0] for r in eligible if r["probabilities"]]),
                eligible_entropy=distribution(entropy))


def legacy_episode(rules,seed,runner,admin,*,greedy,trace,samples=None):
    team = StrategicTeam(rules,runner,np.random.default_rng([seed,341]))
    return episode(rules,seed,controller=team,admin=admin,greedy=greedy,
                   admin_rollout=samples,admin_trace=trace)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--legacy",default="artifacts/v3/admin-73/last.pt",type=Path)
    parser.add_argument("--initial",default="artifacts/v3/admin-73/initial.pt",type=Path)
    parser.add_argument("--old-runner",default="artifacts/v3/living-72/ticks-6075.pt",type=Path)
    parser.add_argument("--runner",default="artifacts/v3/living-72/best.pt",type=Path)
    parser.add_argument("--train-episodes",type=int,default=240)
    parser.add_argument("--eval-episodes",type=int,default=32)
    args = parser.parse_args()
    if args.out.exists() or args.train_episodes<12 or args.train_episodes%12 or args.eval_episodes<1:
        parser.error("Use a new output and positive episode counts, with training a multiple of 12")
    rules = Rules(**json.loads(Path("configs/v3_living.json").read_text(encoding="utf8"))["world"])
    torch.set_num_threads(2)
    start = time.perf_counter()
    seed = 73
    old_runner,runner = load_model(args.old_runner),load_model(args.runner)
    torch.manual_seed(seed)
    model = load_policy(args.initial,"admin","cpu")
    optimizer = torch.optim.Adam(model.parameters(),lr=.0003)
    cfg = Training(width=32,epochs=3,minibatch=32)
    rng = np.random.default_rng(seed)
    training_trace,rows = [],[]
    groups = {k:dict(advantages=[],returns=[],terminal=[],cost=[]) for k in ("noop","edit","eligible_noop")}
    updates = 0
    for start_episode in range(0,args.train_episodes,12):
        trajectories = []
        for i in range(start_episode,start_episode+12):
            trace,samples = [],[]
            row = legacy_episode(rules,seed*100_000+i,old_runner,model,greedy=False,trace=trace,samples=samples)
            rows.append(row)
            trajectories.append(samples)
            training_trace.extend(trace)
            values = np.array([r[-2] for r in samples])
            reward = np.array([r[-1] for r in samples])
            advantages,returns = gae(reward,values,cfg.admin_gamma,cfg.gae)
            for choice,adv,ret in zip(trace,advantages,returns):
                edit = bool(choice["action"])
                keys = ["edit"] if edit else ["noop","eligible_noop"] if choice["legal"]>1 else ["noop"]
                for key in keys:
                    groups[key]["advantages"].append(float(adv))
                    groups[key]["returns"].append(float(ret))
                    groups[key]["terminal"].append(1-2*int(row["success"]))
                    groups[key]["cost"].append(rules.edit_cost*edit)
        _,steps = optimize(trajectories,rules,cfg,model,optimizer,"admin","cpu",rng)
        updates += steps
        if (start_episode+12)%60==0:
            print("Legacy episodes reproduced:",start_episode+12,flush=True)
    legacy = load_policy(args.legacy,"admin","cpu")
    match = all(torch.equal(value,legacy.state_dict()[key]) for key,value in model.state_dict().items())
    evals = {}
    for kind in ("greedy","sampled"):
        trace,finished = [],[]
        for i in range(args.eval_episodes):
            finished.append(legacy_episode(rules,1_000_001_000+i,runner,legacy,greedy=kind=="greedy",trace=trace))
        evals[kind] = dict(**audit_trace(trace),prevented=sum(not r["success"] for r in finished),
                          edit_cost=sum(r["cost"] for r in finished),episodes=len(finished),trace=trace)
    result = dict(training=dict(**audit_trace(training_trace),ppo_minibatch_updates=updates,
                                episodes=len(rows),ticks=sum(r["ticks"] for r in rows),
                                terminal_sum=sum(1-2*int(r["success"]) for r in rows),
                                edit_cost_sum=sum(r["cost"] for r in rows),
                                exact_final_weights=match,trace=training_trace),
                  on_policy_groups={key:{k:distribution(v) for k,v in values.items()} for key,values in groups.items()},
                  evaluation=evals,seconds=time.perf_counter()-start,legacy=args.legacy.as_posix(),
                  historical_runner=args.old_runner.as_posix(),frozen_runner=args.runner.as_posix())
    write_json(args.out,result)
    print("Legacy parameters exactly reproduced:",match,"PPO updates:",updates,flush=True)


if __name__=="__main__":
    main()

