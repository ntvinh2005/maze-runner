"""Diagnose, train and compare Administrators against the frozen V3 team."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .administrator import EditPolicy, counterfactual, encoded_candidates, heuristic
from .admin_audit import audit_trace
from .evaluate import EVAL_START, episode, summarize, verify_replay, write_json
from .strategic import StrategicTeam
from .train import Training, load_policy, optimize, source_digest
from .v3 import atomic_save, load_model
from .world import Rules

FROZEN = Path("artifacts/v3/living-72/best.pt")
BASE = Path("configs/v3_living.json")
VALIDATION = EVAL_START["validation"]+3400
ORACLE_SEEDS = EVAL_START["validation"]+3900
TEST = EVAL_START["test"]+31000


def frozen_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_trial(rules,seed,runner,admin="static",*,record=False,decider=None,samples=None,trace=None,sampled=False,label=None):
    team = StrategicTeam(rules,runner,np.random.default_rng([seed,341]),record=record)
    labels = {"runner":"Frozen V3 Runner · living-72", "admin":label or admin}
    return episode(rules,seed,controller=team,admin=admin,greedy=not sampled,
                   admin_decider=decider,admin_rollout=samples,admin_trace=trace,record=record,labels=labels)


def geometry(world,team,rng):
    _,rows,legal = encoded_candidates(world)
    return int(heuristic(rows,legal).argmax())


def read_model(path):
    state = torch.load(path,map_location="cpu",weights_only=True)
    model = EditPolicy(float(state["cutoff"]))
    model.load_state_dict(state["admin"])
    return model.eval()


def save_model(path,model,args,summary,optimizer=None):
    payload = dict(admin=model.state_dict(),cutoff=model.cutoff,experiment=args.command,
                   frozen_runner=args.runner.as_posix(),frozen_sha=frozen_sha(args.runner),
                   config=args.config.as_posix(),metrics=summary,source_sha256=source_digest())
    if optimizer:
        payload["optimizer"] = optimizer.state_dict()
    atomic_save(path,payload)


def probe(args,rules,runner):
    forks = []
    for i in range(args.episodes):
        preferred_tick = i%args.windows
        visited = 0
        def choose(world,team,rng):
            nonlocal visited
            visited += 1
            if visited==preferred_tick+1 and len(world.choices())>1:
                forks.append(counterfactual(world,team,rng,args.candidates).json())
            return 0
        run_trial(rules,ORACLE_SEEDS+i,runner,decider=choose)
    payload = dict(states=forks,visited_scenarios=args.episodes,legal_states=len(forks),
                   scenario_seeds=list(range(ORACLE_SEEDS,ORACLE_SEEDS+args.episodes)),
                   useful_states=sum(row["best"]!=0 for row in forks),
                   total_branches=sum(len(row["outcomes"]) for row in forks),
                   mean_best_gain=float(np.mean([max(r["values"].values()) for r in forks])) if forks else None,
                   rules=asdict(rules),frozen_sha=frozen_sha(args.runner))
    write_json(args.out,payload)
    print({k:v for k,v in payload.items() if k not in ("states","rules","scenario_seeds")},flush=True)


def mean_net(rules,runner,model,count):
    rows = [run_trial(rules,VALIDATION+j,runner,model)[0] for j in range(count)]
    return dict(episodes=count,net=float(np.mean([r["admin_return"] for r in rows])),
                prevented=sum(not r["success"] for r in rows),edits=sum(r["edits"] for r in rows))


def fit(model,optimizer,buffer,rng):
    sample = [buffer[i] for i in rng.integers(len(buffer),size=min(80,len(buffer)))]
    features = torch.from_numpy(np.stack([f.rows for f in sample]))
    legal = torch.from_numpy(np.stack([f.legal for f in sample]))
    prediction,_ = model.effects(features,legal)
    targets = torch.zeros_like(prediction)
    measured = torch.zeros_like(legal)
    for i,fork in enumerate(sample):
        for action,value in fork.values.items():
            targets[i,action] = value
            measured[i,action] = True
    mse = F.mse_loss(prediction[measured],targets[measured])
    best = torch.tensor([f.best for f in sample])
    logits = (prediction*5).masked_fill(~measured,-torch.inf)
    loss = mse+.15*F.cross_entropy(logits,best)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    return float(loss.detach())


def imitation(args,rules,runner):
    args.out.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    model = EditPolicy()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015)
    buffer = deque(maxlen=768)
    start = time.perf_counter()
    decisions = ticks = count = labelled = updates = useful = branches = 0
    chosen_edits = 0
    rows = []
    best_net = -float("inf")
    while decisions<args.decisions and time.perf_counter()-start<args.seconds:
        def choose(world,team,random):
            nonlocal decisions,labelled,useful,branches,chosen_edits
            decisions += 1
            if len(world.choices())==1:
                return 0
            if (labelled<args.forks and time.perf_counter()-start<args.seconds
                    and (decisions%3==1 or labelled<12)):
                fork = counterfactual(world,team,rng,args.candidates)
                buffer.append(fork)
                labelled += 1
                branches += len(fork.outcomes)
                useful += fork.best!=0
                rows.append(fork.json())
                features,legal = fork.rows,fork.legal
            else:
                _,features,legal = encoded_candidates(world)
            if labelled<18:
                choice = int(heuristic(features,legal).argmax())
            elif rng.random()<.22:
                choice = int(random.integers(int(legal.sum())))
            else:
                scores,_ = model.effects(torch.from_numpy(features),torch.from_numpy(legal))
                choice = int(scores.masked_fill(~torch.from_numpy(legal),-torch.inf).argmax())
            chosen_edits += choice!=0
            return choice

        for _ in range(10):
            if decisions>=args.decisions or time.perf_counter()-start>=args.seconds:
                break
            row,_ = run_trial(rules,args.seed*100000+count,runner,decider=choose)
            ticks += row["ticks"]
            count += 1
        if not buffer:
            continue
        loss = np.mean([fit(model,optimizer,buffer,rng) for _ in range(12)])
        updates += 12
        progress = dict(decisions=decisions,ticks=ticks,episodes=count,forks=labelled,
                        branches=branches,useful=useful,optimizer_updates=updates,loss=float(loss),
                        selected_edits=chosen_edits,seconds=time.perf_counter()-start)
        # Evaluate progressively on a disjoint development band, then save all versions.
        if not (args.out/"best.pt").exists() or count-last_validation>=45:
            scores = []
            for cutoff in (0.,.08,.18):
                model.cutoff = cutoff
                scores.append(dict(cutoff=cutoff,**mean_net(rules,runner,model,args.validation)))
            selection = max(scores,key=lambda r:(r["net"],r["cutoff"]))
            model.cutoff = selection["cutoff"]
            progress["validation"] = scores
            save_model(args.out/f"decisions-{decisions}.pt",model,args,progress,optimizer)
            last_validation = count
            if selection["net"]>best_net:
                best_net = selection["net"]
                save_model(args.out/"best.pt",model,args,progress,optimizer)
            print(progress,flush=True)
        write_json(args.out/"progress.json",progress)
    write_json(args.out/"forks.json",rows)
    progress.update(seconds=time.perf_counter()-start,source=source_digest())
    save_model(args.out/"last.pt",model,args,progress,optimizer)
    write_json(args.out/"run.json",progress)


def initialize_rollouts(runner_path):
    global rollout_runner
    torch.set_num_threads(1)
    rollout_runner = load_model(runner_path)


def ppo_rollouts(rules,state,cutoff,seeds,runner=None):
    model = EditPolicy(cutoff)
    model.load_state_dict({name:torch.from_numpy(weights) for name,weights in state.items()})
    result = []
    for seed in seeds:
        samples = []
        row,_ = run_trial(rules,seed,rollout_runner if runner is None else runner,model,samples=samples,sampled=True)
        result.append((samples,row["ticks"],not row["success"]))
    return result


def ppo(args,rules,runner):
    args.out.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    model = read_model(args.initial).train()
    optimizer = torch.optim.Adam(model.parameters(),lr=.0001)
    config = Training(learning_rate=.0001,entropy=.003,target_kl=.015,epochs=2,minibatch=32)
    start = time.perf_counter()
    count = ticks = decisions = updates = eligible = edits = 0
    rows = []
    selection = mean_net(rules,runner,model,args.validation)
    best = selection["net"]
    save_model(args.out/"best.pt",model,args,dict(decisions=0,validation=selection))
    pool = ProcessPoolExecutor(max_workers=args.workers,initializer=initialize_rollouts,
                               initargs=(args.runner,)) if args.workers>1 else None
    try:
        while decisions<args.decisions and time.perf_counter()-start<args.seconds:
            weights = {k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
            begin = args.seed*100000+count
            if pool:
                tasks = [pool.submit(ppo_rollouts,rules,weights,model.cutoff,range(begin+i,begin+i+3))
                         for i in range(0,12,3)]
                result = [entry for task in tasks for entry in task.result()]
            else:
                result = ppo_rollouts(rules,weights,model.cutoff,range(begin,begin+12),runner)
            samples = [r[0] for r in result]
            count += len(result)
            ticks += sum(r[1] for r in result)
            decisions += sum(len(t) for t in samples)
            eligible += sum(int(row[2].sum())>1 for t in samples for row in t)
            edits += sum(row[3]!=0 for t in samples for row in t)
            metrics,steps = optimize(samples,rules,config,model,optimizer,"admin","cpu",rng)
            updates += steps
            row = dict(decisions=decisions,ticks=ticks,episodes=count,window_prevented=sum(r[2] for r in result),
                       eligible=eligible,edits=edits,optimizer_updates=updates,
                       seconds=time.perf_counter()-start,**metrics)
            rows.append(row)
            if len(rows)%8==0 or time.perf_counter()-start>=args.seconds or decisions>=args.decisions:
                check = mean_net(rules,runner,model,args.validation)
                row["validation"] = check
                if check["net"]>best:
                    best = check["net"]
                    save_model(args.out/"best.pt",model,args,row,optimizer)
                print(row,flush=True)
            save_model(args.out/"last.pt",model,args,row,optimizer)
            write_json(args.out/"run.json",dict(rows=rows,seed=args.seed,initial=args.initial.as_posix(),**row))
    finally:
        if pool:
            pool.shutdown()


def paired(left,right):
    wins = np.array([not x["success"] for x in left])
    comparison = np.array([not x["success"] for x in right])
    delta = np.array([a["admin_return"]-b["admin_return"] for a,b in zip(left,right)])
    indices = np.random.default_rng(119).integers(0,len(delta),size=(3000,len(delta)))
    gap = wins.astype(float)-comparison
    both_times = [a["ticks"]-b["ticks"] for a,b in zip(left,right) if a["success"] and b["success"]]
    return dict(learned_only=int(np.sum(wins & ~comparison)),baseline_only=int(np.sum(comparison & ~wins)),
                prevention_gap=float(gap.mean()),prevention_ci=np.quantile(gap[indices].mean(1),[.025,.975]).tolist(),
                net_gap=float(delta.mean()),net_ci=np.quantile(delta[indices].mean(1),[.025,.975]).tolist(),
                both_escaped=len(both_times),
                mean_escape_delay_on_joint_successes=float(np.mean(both_times)) if both_times else None)


def score(rows,trace):
    result = summarize(rows)
    result.update(survival=1-sum(r.get("eliminated",0) for r in rows)/sum(r["runners"] for r in rows),
                  actions=audit_trace(trace))
    return result


def matchup(rules,runner,key,models,seed,record=False):
    label = {"geometry":"Geometry heuristic (scripted)","legacy":"V3 Administrator (learned)",
             "imitation":"V3.1 Administrator (imitation)","ppo":"V3.1 Administrator (imitation + PPO)",
             "counterfactual":"Counterfactual reference (privileged diagnostic)"}.get(key,key)
    decider = geometry if key=="geometry" else None
    if key=="counterfactual":
        def decider(world,team,rng):
            return counterfactual(world,team,rng,4).best if len(world.choices())>1 else 0
    trace = []
    row,replay = run_trial(rules,seed,runner,models.get(key,key),decider=decider,label=label,record=record,trace=trace)
    return row,replay,trace


def load_admins(args):
    models = {"legacy":load_policy(args.legacy,"admin","cpu")}
    if args.initial:
        models["imitation"] = read_model(args.initial)
    if args.refined:
        models["ppo"] = read_model(args.refined)
    return models


def evaluate_arm(args,rules,key):
    torch.set_num_threads(1)
    runner = load_model(args.runner)
    models = load_admins(args) if key in ("legacy","imitation","ppo") else {}
    start,count = (ORACLE_SEEDS,min(args.episodes,20)) if args.development else (TEST,args.episodes)
    rows,traces = [],[]
    for seed in range(start,start+count):
        row,_,trace = matchup(rules,runner,key,models,seed)
        rows.append(row)
        traces.extend(trace)
    result = dict(summary=score(rows,traces),episodes=rows)
    print(key,result["summary"]["wins"],result["summary"]["admin_return"],flush=True)
    return result


def evaluate(args,rules,runner):
    models = load_admins(args)
    seed_start = ORACLE_SEEDS if args.development else TEST
    start = time.perf_counter()
    names = ["static","random","delay","legacy","geometry",*(k for k in ("imitation","ppo") if k in models)]
    if args.development:
        names.append("counterfactual")
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(len(names),args.workers)) as pool:
            pending = {key:pool.submit(evaluate_arm,args,rules,key) for key in names}
            outputs = {key:future.result() for key,future in pending.items()}
    else:
        outputs = {key:evaluate_arm(args,rules,key) for key in names}
    learned = "ppo" if args.select_ppo else "imitation"
    comparisons = {m:{b:paired(outputs[m]["episodes"],outputs[b]["episodes"]) for b in ("static","random","geometry","delay")}
                   for m in ("imitation","ppo") if m in outputs}
    qualified = (not args.development and learned in comparisons
                 and all(comparisons[learned][baseline]["prevention_gap"]>=.10
                                                and comparisons[learned][baseline]["net_gap"]>0
                                                for baseline in ("static","random"))
                 and outputs[learned]["summary"]["invalid_edit_rate"]==0)
    recorded = []
    if args.replay and learned in outputs:
        left,right = outputs[learned]["episodes"],outputs["static"]["episodes"]
        vindicated = [x for x,y in zip(left,right) if not x["success"] and y["success"] and x["edits"]]
        adapt = [x for x in left if x["success"] and x["edits"] and x["cognitive"]["blocked"]]
        if not adapt:
            adapt = [x for x in left if x["success"] and x["edits"]]
        for theme,examples in (("prevented",vindicated),("adapted",adapt)):
            if not examples:
                continue
            chosen = max(examples,key=lambda r:(r["cognitive"]["blocked"],r["edits"],r["ticks"]))
            for key in (learned,"static"):
                _,replay,_ = matchup(rules,runner,key,models,chosen["seed"],record=True)
                path = args.replay/f"{theme}-{key}.json"
                write_json(path,replay)
                verify_replay(json.loads(path.read_text(encoding="utf8")))
                recorded.append(path.as_posix())
    write_json(args.out,dict(scenarios=outputs,paired=comparisons,selected=learned,qualified=qualified,
                            development=args.development,
                            rules=asdict(rules),frozen_sha=frozen_sha(args.runner),runner=args.runner.as_posix(),
                            replays=recorded,seed_start=seed_start,seconds=time.perf_counter()-start,
                            checkpoints={"legacy":str(args.legacy),"imitation":str(args.initial),"ppo":str(args.refined)}))


def showcase(args,rules,runner):
    source = json.loads(args.probe_report.read_text(encoding="utf8"))
    state = next(s for s in source["states"] if s["seed"]==args.scenario and s["best"])
    if Rules(**source["rules"])!=rules or source["frozen_sha"]!=frozen_sha(args.runner):
        raise ValueError("Use the same frozen Runner and rules as the probe")
    result = {}
    for name,action in (("static",0),("counterfactual",state["best"])):
        def choose(world,team,rng):
            return action if world.tick==state["tick"] else 0
        row,replay = run_trial(rules,state["seed"],runner,record=True,decider=choose,
                               label="Counterfactual reference (privileged diagnostic)" if action else "Static")
        expected = state["outcomes"][str(action)]
        if any(row[k]!=v for k,v in expected.items()):
            raise RuntimeError("Selected counterfactual failed to reproduce")
        path = args.out/f"{name}.json"
        write_json(path,replay)
        verify_replay(json.loads(path.read_text(encoding="utf8")))
        result[name] = {**expected,"path":path.as_posix()}
    print(result,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command",choices=("probe","imitation","ppo","evaluate","showcase"))
    p.add_argument("--config",type=Path,default=BASE)
    p.add_argument("--runner",type=Path,default=FROZEN)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--initial",type=Path)
    p.add_argument("--refined",type=Path)
    p.add_argument("--legacy",type=Path,default=Path("artifacts/v3/admin-73/last.pt"))
    p.add_argument("--replay",type=Path)
    p.add_argument("--episodes",type=int,default=128)
    p.add_argument("--validation",type=int,default=24)
    p.add_argument("--candidates",type=int,default=4)
    p.add_argument("--windows",type=int,default=2)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--decisions",type=int,default=2000)
    p.add_argument("--forks",type=int,default=180)
    p.add_argument("--seconds",type=float,default=160)
    p.add_argument("--seed",type=int,default=81)
    p.add_argument("--development",action="store_true")
    p.add_argument("--select-ppo",action="store_true")
    p.add_argument("--probe-report",type=Path)
    p.add_argument("--scenario",type=int)
    args = p.parse_args()
    if args.out.exists() or args.replay and args.replay.exists():
        p.error("Use a new output path")
    if min(args.episodes,args.validation,args.candidates,args.windows,args.workers,args.decisions,args.forks,args.seconds)<=0 or not 0<=args.seed<1000:
        p.error("Use positive budgets and a seed in 0..999")
    if args.command=="ppo" and not args.initial:
        p.error("PPO requires an imitation checkpoint")
    if args.select_ppo and not args.refined:
        p.error("Selecting PPO requires a PPO checkpoint")
    if args.command=="showcase" and (not args.probe_report or args.scenario is None):
        p.error("Showcase needs a probe report and a scenario with a useful edit")
    torch.set_num_threads(2)
    rules = Rules(**json.loads(args.config.read_text(encoding="utf8"))["world"])
    runner = load_model(args.runner)
    before = {k:v.clone() for k,v in runner.state_dict().items()}
    {"probe":probe,"imitation":imitation,"ppo":ppo,"evaluate":evaluate,"showcase":showcase}[args.command](args,rules,runner)
    if any(not torch.equal(v,before[k]) for k,v in runner.state_dict().items()):
        raise RuntimeError("Frozen Runner changed during the experiment")


if __name__ == "__main__":
    main()

