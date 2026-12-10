"""Resume backward-curriculum PPO from authentic, audited scenario prefixes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .v3 import atomic_save
from .v4_match import save
from .v521 import TEAM
from .v52_agents import load52
from .v53 import init_worker, sha, snapshot
from .v54_learning import optimize
from .v54_strategy import Policy54
from .v55_bank import STAGES, load_bank, resume_state, source_items
from .v55_match import Session55, rules_for, run

WORKER = None
WINDOW = 78


def mission_reward(row,events,population):
    reward=np.full(len(events),-.00065,dtype=np.float32)
    exits={}
    recovery={}
    for j,step in enumerate(events):
        for e in step:
            kind=e["kind"]
            if kind=="exit_unlocked":
                reward[j]+=.18
            elif kind=="escape":
                reward[j]+=.55/population
                exits[e["runner"]]=j
            elif kind=="eliminated":
                reward[j]-=.65/population
            elif kind=="recovered":
                recovery[e["runner"]]=j
    rewarded=set()
    assists=set()
    for j,step in enumerate(events):
        for e in step:
            kind=e["kind"]
            receiver=e.get("receiver")
            if (receiver not in rewarded and kind=="speech_delivered" and
                    e["type"] in ("EXIT_FOUND","EXIT_UNLOCKED") and exits.get(receiver,-1)>j):
                reward[j]+=.075/population
                rewarded.add(receiver)
            if receiver not in assists and kind=="give_food" and recovery.get(receiver,-1)>j:
                reward[j]+=.075/population
                assists.add(receiver)
    if not row.get("truncated") and row["success"]:
        reward[-1]+=1.6
    return reward


def begin(parent,state,mode,seed):
    return resume_state(parent,state) if parent else Session55(rules_for(mode),seed,mode)


def worker(job):
    global WORKER
    weights,parent,state,mode,seed,training,window,deadline=job
    if WORKER is None:
        WORKER=Policy54().eval()
    WORKER.load_state_dict({name:torch.from_numpy(value) for name,value in weights.items()})
    s=begin(parent,state,mode,seed)
    w=s.world
    start=w.tick
    alive_at_start=sum(h>0 for h in w.health)
    escaped_before=sum(w.escaped)
    s.tick_origin=start
    s.learning=training
    s.events=[]
    s.samples=[]
    s.central=[]
    stop=start+window if parent else None
    row,_,data=run(mode,w.rules,w.seed,WORKER,session=s,learning=training,deadline=deadline,stop_tick=stop)
    stage=state["stage"] if state else "e5"
    measured=dict(stage=stage,seed=w.seed,start=start,ticks=w.tick-start,started_alive=alive_at_start,
                  started_escaped=escaped_before,escaped=row["escaped"]-escaped_before,full=row["success"],
                  alive=row["survived"],new_deaths=alive_at_start-row["survived"],
                  remaining_all_escaped=row["escaped"]==alive_at_start and row["survived"]==alive_at_start,
                  unlocked=row["key_delivery"],food_transfers=row["food_transfers"],cut=not w.done)
    return measured,data


def samples_for(bank,split,max_per_stage):
    pairs=[]
    for stage in STAGES:
        selected=source_items(bank,split,(stage,))
        selected.sort(key=lambda pair:(-pair[1]["alive"],pair[0]["seed"]))
        pairs.extend(selected[:max_per_stage])
    return pairs


def evaluate(pool,actor,bank,split,window,n,deadline=None):
    jobs=[(snapshot(actor),parent,state,bank["mode"],parent["seed"],False,window,deadline)
          for parent,state in samples_for(bank,split,n)]
    rows=[row for row,_ in pool.map(worker,jobs)]
    sections={}
    for key in (*STAGES,"all"):
        subset=[r for r in rows if key=="all" or r["stage"]==key]
        if not subset:
            continue
        sections[key]=dict(n=len(subset),remaining_all_escaped=sum(r["remaining_all_escaped"] for r in subset),
                           full=sum(r["full"] for r in subset),mean_escape=float(np.mean([r["escaped"] for r in subset])),
                           new_deaths=sum(r["new_deaths"] for r in subset))
    return dict(summary=sections,rows=rows)


def merit(evaluation):
    a=evaluation["summary"]["all"]
    return [a["remaining_all_escaped"],a["full"],-a["new_deaths"],a["mean_escape"]]


def train(args):
    rng=np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    bank=load_bank(args.bank)
    mode=bank["mode"]
    anchor=load52(TEAM)
    actor=Policy54().eval()
    actor.load_state_dict(anchor.state_dict())
    critic=nn.Sequential(nn.Linear(14,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
    opt=torch.optim.Adam([{"params":actor.parameters(),"lr":5e-5},{"params":critic.parameters(),"lr":4e-4}])
    signature=dict(bank=sha(args.bank),anchor=sha(TEAM),seed=args.seed,mode=mode,reward=args.reward,
                   window=args.window,validation=args.validation,rollouts=args.rollouts)
    args.out.mkdir(parents=True,exist_ok=True)
    ticks=updates=round_id=0
    total_seconds=0.
    history=[]
    consumed=Counter()
    milestones=["e1"]
    best=None
    if args.resume:
        data=torch.load(args.resume,map_location="cpu",weights_only=True)
        if data["signature"]!=signature:
            raise ValueError("Resume requires the same scenario bank, seed and training settings")
        actor.load_state_dict(data["model"])
        critic.load_state_dict(data["critic"])
        opt.load_state_dict(data["optimizer"])
        torch.set_rng_state(data["torch_rng"])
        rng.bit_generator.state=data["rng"]
        ticks,updates,round_id,total_seconds=data["progress"]
        history,consumed,milestones,best=data["history"],Counter(data["consumed"]),data["milestones"],data["best"]
    start=perf_counter()
    deadline=start+args.seconds
    by_stage={key:source_items(bank,"train",(key,)) for key in STAGES}
    if any(not rows for rows in by_stage.values()):
        raise ValueError("Every targeted curriculum stage needs genuine training states")

    def write(row, better):
        base=dict(version=55,mode=mode,model=actor.state_dict(),selection=row,signature=signature)
        if better:
            atomic_save(args.out/"best.pt",base)
        atomic_save(args.out/"last.pt",dict(base,critic=critic.state_dict(),optimizer=opt.state_dict(),
                    torch_rng=torch.get_rng_state(),rng=rng.bit_generator.state,best=best,history=history,
                    milestones=milestones,consumed=dict(consumed),progress=[ticks,updates,round_id,
                    total_seconds+perf_counter()-start]))
        save(args.out/"curve.json",dict(history=history,seconds=total_seconds+perf_counter()-start,
                                      consumed=dict(consumed),signature=signature))

    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        if not history:
            early=evaluate(pool,actor,bank,"validation",args.window,args.validation)
            best=merit(early)
            row=dict(round=0,ticks=0,updates=0,validation=early,merit=best)
            history.append(row)
            write(row,True)
            print(args.reward,"initial",best,flush=True)
        initial=history[0]["merit"]
        counts=(.17,.36,.57)
        while ticks+args.window<=args.ticks and perf_counter()<deadline:
            for threshold,name in zip(counts,STAGES[1:]):
                if ticks>=threshold*args.ticks and name not in milestones:
                    milestones.append(name)
            if (len(milestones)==4 and ticks>=.78*args.ticks and best[0]>initial[0] and "e5" not in milestones):
                milestones.append("e5")
            current=milestones[-1]
            jobs=[]
            reserved=0
            weights=snapshot(actor)
            for j in range(args.rollouts):
                stage=current if j%3!=2 else milestones[int(rng.integers(len(milestones)))]
                if stage=="e5":
                    parent,state=None,None
                    charge=rules_for(mode).horizon
                    seed=5_910_000+args.seed*1000+round_id*args.rollouts+j
                else:
                    group=by_stage[stage]
                    parent,state=group[int(rng.integers(len(group)))]
                    charge=args.window
                    seed=parent["seed"]
                if ticks+reserved+charge>args.ticks:
                    continue
                reserved+=charge
                jobs.append((weights,parent,state,mode,seed,True,args.window,deadline))
            if not jobs:
                break
            episodes=[]
            for result,data in pool.map(worker,jobs):
                ticks+=result["ticks"]
                consumed[result["stage"]]+=result["ticks"]
                if result["ticks"] and data[3]:
                    episodes.append(data)
            if not episodes:
                break
            stats=optimize(actor,critic,anchor,opt,episodes,rng,epochs=2,cap=800,
                           rewarder=mission_reward if args.reward=="mission" else None)
            updates+=stats["updates"]
            round_id+=1
            row=dict(round=round_id,ticks=ticks,updates=updates,stage=current,optimization=stats)
            better=False
            if round_id%7==0 or ticks+4*args.window>args.ticks:
                check=evaluate(pool,actor,bank,"validation",args.window,args.validation,deadline)
                if perf_counter()<deadline:
                    row.update(validation=check,merit=merit(check))
                    better=row["merit"]>best
                    if better:
                        best=row["merit"]
            history.append(row)
            write(row,better)
            print(args.reward,round_id,ticks,updates,current,row.get("merit"),flush=True)


def heldout(args):
    bank=load_bank(args.bank)
    data={}
    sources={"frozen":None,**dict(zip(args.labels,args.checkpoints))}
    for name,path in sources.items():
        actor=Policy54().eval()
        state=load52(TEAM).state_dict() if path is None else torch.load(path,map_location="cpu",weights_only=True)["model"]
        actor.load_state_dict(state)
        with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
            data[name]=evaluate(pool,actor,bank,"heldout",args.window,args.validation)
    save(args.out,data)
    print({k:v["summary"]["all"] for k,v in data.items()},flush=True)


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(required=True)
    training=actions.add_parser("train")
    training.add_argument("--reward",choices=("original","mission"),default="mission")
    training.add_argument("--seed",type=int,default=55)
    training.add_argument("--ticks",type=int,default=22500)
    training.add_argument("--seconds",type=float,default=900)
    training.add_argument("--rollouts",type=int,default=12)
    training.add_argument("--resume",type=Path)
    training.set_defaults(func=train)
    evaluation=actions.add_parser("evaluate")
    evaluation.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    evaluation.add_argument("--labels",nargs="+",required=True)
    evaluation.set_defaults(func=heldout)
    for sub in (training,evaluation):
        sub.add_argument("--bank",type=Path,default=Path("artifacts/v55/bank/scenarios.json"))
        sub.add_argument("--window",type=int,default=WINDOW)
        sub.add_argument("--validation",type=int,default=4)
        sub.add_argument("--workers",type=int,default=4)
        sub.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.func(args)


if __name__=="__main__":
    main()
