"""Resumable V5.3 training and paired evaluation on the existing survival world."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .v3 import atomic_save
from .v4_match import ADMINS,save
from .v5 import summarize
from .v521 import TEAM as INITIAL
from .v52 import optimize,pack_buffer
from .v52_agents import Policy52,load52
from .v52_match import PRESETS,WARDENS,Session52,play,setup
from .v53_learning import discounted,faction_rewards,optimize_ppo

ROOT=Path("artifacts/v53")
TRAINING=Path("artifacts/v53-training")
STAGES=(
    ("farming",17,"static"),("light",17,"static"),("standard",17,"static"),
    ("strong-night",17,"static"),("strong-night",17,"random"),
    ("light",25,"static"),("light",31,"static"),("predator-night",17,"static"),
)
VALID=5_810_000
TEST=5_830_000
_POLICIES={}


def init_worker():
    torch.set_num_threads(1)


def snapshot(model):
    return {key:t.detach().cpu().numpy().copy() for key,t in model.state_dict().items()}


def worker_policy(name,weights):
    if weights is None:
        return None
    if name not in _POLICIES:
        _POLICIES[name]=Policy52(transfer=False).eval()
    model=_POLICIES[name]
    model.load_state_dict({key:torch.from_numpy(t) for key,t in weights.items()})
    return model


def config(stage,mode="specialized",**overrides):
    preset,size,_=STAGES[stage]
    if stage==4:
        overrides.setdefault("training_modules",True)
    return setup(size,preset,mode,economy="balanced",access_keys=2 if mode=="hidden" else 1,**overrides)


def rollout(job):
    (rules,seed,weights,opponent,admin,warden,method,faction,teacher,deadline)=job
    learning=method!="eval"
    recording=method=="ppo"
    warden_model=worker_policy("warden",weights if faction=="warden" else opponent)
    team=worker_policy("team",opponent if faction=="warden" else weights)
    trace=[] if recording else None
    transitions=[] if recording else None
    session=Session52(rules,seed)
    row,_,examples=play(rules,seed,"teacher" if team is None else "learned",admin,warden,model=team,
                        warden_model=warden_model,collect=learning and faction=="loyal",
                        collect_warden=learning and faction=="warden",sample=learning and not teacher,
                        teacher=teacher,session=session,trace=trace,frugal_teacher=learning,deadline=deadline,
                        transition_events=transitions)
    if row.get("truncated"):
        return row,[]
    if recording:
        returns=discounted(faction_rewards(row,transitions,rules.population,faction))
        return row,[(entry,logp,value,float(returns[tick])) for tick,_,entry,logp,value in trace]
    if learning:
        # Thin routine observations; retain recovery and rare interactions for imitation.
        examples=[entry for j,(_,entry) in enumerate(examples) if j%4==0 or entry[7]!=0 and j%3==0]
    return row,examples


def aggregate(pool,weights,rules,seeds,admin="static",warden="scripted",opponent=None,deadline=None):
    jobs=[(rules,seed,weights,opponent,admin,warden,"eval","loyal",False,deadline) for seed in seeds]
    rows=[row for row,_ in pool.map(rollout,jobs) if not row.get("truncated")]
    if not rows:
        return None,rows
    return summarize(rows),rows


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def remember(out,phase,payload,row):
    atomic_save(out/"last.pt",payload)
    weight=dict(version=52,model=payload["model"],selection=row,spec=payload["spec"])
    if phase:
        atomic_save(out/"best.pt",weight)
    if row["round"]%4==0:
        atomic_save(out/f"round-{row['round']:04d}.pt",weight)


def train(args):
    if min(args.workers,args.rollouts,args.ticks,args.seconds,args.validation)<1:
        raise ValueError("Positive training budgets are required")
    if args.faction=="warden" and (args.method!="ppo" or not args.opponent):
        raise ValueError("Warden PPO requires a frozen Loyal checkpoint")
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    model=load52(args.initial)
    opponent=snapshot(load52(args.opponent)) if args.opponent else None
    optimizer=torch.optim.Adam(model.parameters(),lr=.00022 if args.method=="ppo" else .00042,eps=1e-5)
    spec=dict(method=args.method,seed=args.seed,faction=args.faction,stage=args.stage,
              max_stage=args.max_stage,validation=args.validation,initial=sha(args.initial),
              opponent=sha(args.opponent) if args.opponent else None,workers=args.workers,rollouts=args.rollouts)
    bank=[deque(maxlen=1300) for _ in range(3)]
    stage=args.stage
    episode=ticks=transitions=updates=round_id=0
    history=[]
    best=(-1.,)
    total_seconds=0.
    if args.resume:
        saved=torch.load(args.resume,map_location="cpu",weights_only=True)
        if saved["spec"]!=spec:
            raise ValueError("Resume requires matching training options and source checkpoints")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        rng.bit_generator.state=saved["rng"]
        ticks,transitions,updates,episode,round_id,stage=saved["progress"]
        bank=[deque((tuple(v.numpy() if isinstance(v,torch.Tensor) else v for v in e) for e in group),
                    maxlen=1300) for group in saved["buffer"]]
        history=saved["history"]
        best=tuple(saved["merit"])
        total_seconds=saved["seconds"]
    args.out.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    deadline=start+args.seconds
    mode="hidden" if args.faction=="warden" else "specialized"
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        while perf_counter()<deadline:
            if args.ticks-ticks<config(stage,mode).horizon:
                break
            weights=snapshot(model)
            jobs=[]
            reserved=0
            for j in range(args.rollouts):
                # Retain an earlier scenario in every block after promotion.
                index=int(rng.integers(stage)) if stage and j%4==3 and args.faction=="loyal" else stage
                rules=config(index,mode)
                if ticks+reserved+rules.horizon>args.ticks:
                    break
                reserved+=rules.horizon
                seed=6_000_000+args.seed*100_000+episode+j
                jobs.append((rules,seed,weights,opponent,STAGES[index][2],
                             "learned" if mode=="hidden" else "scripted",args.method,args.faction,
                             args.method=="imitation" and (episode+j)%4==0,deadline))
            if not jobs:
                break
            dataset=[]
            episode+=len(jobs)
            for row,items in pool.map(rollout,jobs):
                ticks+=row["ticks"]
                transitions+=row["transitions"]
                if row.get("truncated"):
                    continue
                dataset.extend(items)
            if not dataset:
                break
            if args.method=="imitation":
                for item in dataset:
                    travel=not bool(item[0][item[5],-3])
                    bank[2 if travel else 1 if item[7] else 0].append(item)
                losses=[]
                for _ in range(10):
                    selected=[g[i] for g,n in zip(bank,(20,25,83)) if g for i in rng.integers(len(g),size=n)]
                    losses.append(optimize(model,optimizer,selected))
                metrics=dict(loss=float(np.mean(losses)),updates=len(losses))
            else:
                keep=rng.choice(len(dataset),size=min(len(dataset),2000),replace=False)
                metrics=optimize_ppo(model,optimizer,[dataset[i] for i in keep],rng,
                                     bc=.08 if mode=="specialized" else 0.)
            updates+=metrics["updates"]
            round_id+=1
            row=dict(round=round_id,episode=episode,ticks=ticks,transitions=transitions,updates=updates,
                     stage=stage,elapsed=total_seconds+perf_counter()-start,optimization=metrics)
            if ((round_id==1 or round_id%4==0 or args.ticks-ticks<2*config(stage,mode).horizon)
                and deadline-perf_counter()>4):
                evaluation=validate(pool,model,opponent,args.faction,stage,args.validation,deadline)
                row.update(evaluation)
            merit=row.get("merit")
            improved=merit is not None and tuple(merit)>best
            if improved:
                best=tuple(merit)
            if (row.get("stage_validation",{}).get("success",0.)>=.65 and stage<args.max_stage
                and args.faction=="loyal"):
                stage+=1
                row["promoted_to"]=stage
            history.append(row)
            elapsed=total_seconds+perf_counter()-start
            payload=dict(version=52,model=model.state_dict(),optimizer=optimizer.state_dict(),spec=spec,
                         progress=[ticks,transitions,updates,episode,round_id,stage],merit=list(best),
                         history=history,buffer=pack_buffer(bank),rng=rng.bit_generator.state,
                         torch_rng=torch.get_rng_state(),seconds=elapsed)
            remember(args.out,improved,payload,row)
            save(args.out/"run.json",dict(spec=spec,history=history))
            print(f"{row['round']} {ticks} ticks {updates} updates {elapsed:.1f}s stage {stage} "
                  f"validation {row.get('merit','-')}",flush=True)


def validate(pool,model,opponent,faction,stage,count,deadline):
    weights=snapshot(model)
    if faction=="warden":
        stats,_=aggregate(pool,opponent,config(stage,"hidden"),range(VALID+2000,VALID+2000+count),
                          warden="learned",opponent=weights,deadline=deadline)
        if not stats or stats["episodes"]!=count:
            return {}
        return dict(stage_validation=stats,merit=[stats["saboteur_win"],stats["all_alive"],-stats["escaped"]])
    primary,_=aggregate(pool,weights,config(stage),range(VALID+stage*100,VALID+stage*100+count),
                        admin=STAGES[stage][2],deadline=deadline)
    anchor=primary if stage==3 else aggregate(pool,weights,config(3),range(VALID+300,VALID+300+count),
                                              deadline=deadline)[0]
    if not primary or not anchor or min(primary["episodes"],anchor["episodes"])!=count:
        return {}
    return dict(stage_validation=primary,strong_validation=anchor,
                merit=[anchor["success"],anchor["escaped"],anchor["survived"],primary["success"]])


def compare(args):
    start=perf_counter()
    groups={}
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for label,path in (("baseline",args.initial),("candidate",args.candidate)):
            weights=snapshot(load52(path)) if path else None
            if weights is None:
                continue
            for stage in args.stages:
                rules=config(stage,communication=not args.no_communication,capabilities=not args.no_abilities)
                stats,rows=aggregate(pool,weights,rules,range(args.seed,args.seed+args.count),admin=STAGES[stage][2])
                groups[f"{label}/{stage}"]=dict(summary=stats,rows=rows,rules=asdict(rules),model=str(path),sha=sha(path))
                print(label,STAGES[stage],stats["wins"],stats["episodes"],stats["survived"],flush=True)
    save(args.out,dict(groups=groups,seconds=perf_counter()-start))


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    trainer=sub.add_parser("train")
    trainer.add_argument("--method",choices=("imitation","ppo"),default="imitation")
    trainer.add_argument("--faction",choices=("loyal","warden"),default="loyal")
    trainer.add_argument("--seed",type=int,default=73)
    trainer.add_argument("--ticks",type=int,default=101000)
    trainer.add_argument("--seconds",type=float,default=900)
    trainer.add_argument("--stage",type=int,choices=range(len(STAGES)),default=0)
    trainer.add_argument("--max-stage",type=int,choices=range(len(STAGES)),default=3)
    trainer.add_argument("--rollouts",type=int,default=10)
    trainer.add_argument("--validation",type=int,default=8)
    trainer.add_argument("--resume",type=Path)
    trainer.add_argument("--opponent",type=Path)
    evaluation=sub.add_parser("compare")
    evaluation.add_argument("--candidate",type=Path)
    evaluation.add_argument("--count",type=int,default=16)
    evaluation.add_argument("--seed",type=int,default=TEST)
    evaluation.add_argument("--stages",type=int,nargs="+",choices=range(len(STAGES)),default=[1,2,3])
    evaluation.add_argument("--no-communication",action="store_true")
    evaluation.add_argument("--no-abilities",action="store_true")
    for command in (trainer,evaluation):
        command.add_argument("--initial",type=Path,default=INITIAL)
        command.add_argument("--out",type=Path,required=True)
        command.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.command=="train":
        train(args)
    else:
        compare(args)


if __name__=="__main__":
    main()
