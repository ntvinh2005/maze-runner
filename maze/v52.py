"""Bounded survival training, paired evaluations, and V5.2 replay tools."""
import argparse
from collections import deque
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .v3 import atomic_save
from .v4_match import ADMINS,save
from .v5 import summarize
from .v52_agents import CHECKPOINT, GWIDTH, OWIDTH, Policy52,load52
from .v52_match import ECONOMIES,PRESETS,TEAM,WARDENS,play,setup,verify52

TEST=5_620_000
VALID=5_600_000
BALANCED_VALID=5_725_000


def balanced_stage(target, episode):
    stages=("needs","farming","light","standard","strong-night")
    if target not in (*stages,"integrated"):
        return target
    ceiling=stages.index(target) if target in stages else len(stages)
    index=min(episode//4,ceiling)
    return (*stages,"integrated")[index]


def batch(data):
    n=len(data)
    max_goals=max(len(e[0]) for e in data)
    max_options=max(len(e[3]) for e in data)
    goals=np.zeros((n,max_goals,GWIDTH),np.float32)
    options=np.zeros((n,max_options,OWIDTH),np.float32)
    gmask=np.zeros((n,max_goals),bool)
    omask=np.zeros((n,max_options),bool)
    for i,e in enumerate(data):
        goals[i,:len(e[0])]=e[0]
        options[i,:len(e[3])]=e[3]
        gmask[i,:len(e[0])]=True
        omask[i,:len(e[3])]=True
    x=[torch.from_numpy(v) for v in (goals,np.stack([e[1] for e in data]),
                                     np.stack([e[2] for e in data]),options,gmask,omask)]
    split=torch.tensor([e[4] for e in data])
    speech=torch.arange(max_options)[None,:]<split[:,None]
    return x,split,speech


def optimize(model,opt,data,returns=None):
    (goals,state,extra,options,gm,om),split,speech=batch(data)
    goal,value=model.goals(goals,state,extra,gm)
    raw=model.options(options,state,extra,om)
    voice=raw.masked_fill(~speech,-torch.inf)
    tool=raw.masked_fill(speech,-torch.inf)
    label=lambda k:torch.tensor([e[k] for e in data])
    if returns is None:
        loss=F.cross_entropy(goal,label(5))+.45*F.cross_entropy(voice,label(6))+.8*F.cross_entropy(tool,split+label(7))
    else:
        target=torch.tensor(returns,dtype=torch.float32)
        advantage=(target-value.detach()).clamp(-3,3)
        def logp(logits,column):
            return logits.log_softmax(-1).gather(1,column[:,None]).squeeze(1)
        chosen=logp(goal,label(8))+.25*logp(voice,label(9))
        chosen=chosen+.7*logp(tool,split+label(10))*label(11)
        loss=-(chosen*advantage).mean()+.5*F.mse_loss(value,target)
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(),.65)
    opt.step()
    return float(loss.detach())


def pack_buffer(groups):
    return [[tuple(torch.from_numpy(v) if isinstance(v,np.ndarray) else v for v in e) for e in group] for group in groups]


def unpack_buffer(groups):
    return [deque((tuple(v.numpy() if isinstance(v,torch.Tensor) else v for v in e) for e in group),maxlen=2500)
            for group in groups]


def train(args):
    if args.ticks<1 or args.episodes<1 or args.validation<1 or args.seconds<=0:
        raise ValueError("Training needs positive budgets")
    torch.manual_seed(args.seed)
    rng=np.random.default_rng([args.seed,520])
    model=load52(args.initial) if args.initial else Policy52()
    if args.preserve_recovery_head:
        model.option.requires_grad_(False)
        model.base.options.requires_grad_(False)
    opt=torch.optim.Adam(model.parameters(),lr=.00018 if args.algorithm=="rl" else .0015)
    groups=[deque(maxlen=2500) for _ in range(3)]
    history=[]
    merit=(-1.,)
    cursor=ticks=transitions=updates=0
    spec=dict(size=args.size,preset=args.preset,algorithm=args.algorithm,seed=args.seed,
              validation=args.validation)
    if args.balance_travel:
        spec["balance_travel"]=True
    if args.economy!="legacy":
        spec["economy"]=args.economy
    if args.preserve_recovery_head:
        spec["preserve_recovery_head"]=True
    args.out.mkdir(parents=True,exist_ok=True)
    if args.resume:
        p=torch.load(args.resume,map_location="cpu",weights_only=True)
        if p["spec"]!=spec:
            raise ValueError("Resume with the same size, preset, algorithm, seed and validation count")
        model.load_state_dict(p["model"])
        opt.load_state_dict(p["optimizer"])
        rng.bit_generator.state=p["rng"]
        torch.set_rng_state(p["torch_rng"])
        groups=unpack_buffer(p["buffer"])
        history=p["history"]
        cursor,ticks,transitions,updates=p["progress"]
        merit=tuple(p["merit"])
    start=perf_counter()
    stop=cursor+args.episodes
    last_loss=0.
    while cursor<stop and ticks<args.ticks and (not history or perf_counter()-start<args.seconds):
        seed=5_503_000+args.seed*1000+cursor
        stage="needs" if args.algorithm=="imitation" and cursor<8 and args.preset in ("farming","light","strong-night") else args.preset
        if args.preset in ("light","strong-night") and 8<=cursor<16 and args.algorithm=="imitation":
            stage="farming"
        if args.economy=="balanced" and args.algorithm=="imitation":
            stage=balanced_stage(args.preset,cursor)
        rules=setup(args.size,stage,economy=args.economy)
        row,_,records=play(rules,seed,"learned",model=model.eval(),collect=True,sample=True,
                           teacher=args.algorithm=="imitation" and (cursor<8 or cursor%4==0))
        ticks+=row["ticks"]
        transitions+=row["transitions"]
        cursor+=1
        if args.algorithm=="rl":
            # A frozen rollout is followed by a single update on real decisions.
            chosen=rng.choice(len(records),min(192,len(records)),replace=False)
            reward=1.1*row["success"]+.7*row["escaped"]/rules.population+.3*row["survived"]/rules.population+.12*row["key_delivery"]
            returns=[reward*.998**max(0,row["ticks"]-1-records[j][0]) for j in chosen]
            last_loss=optimize(model,opt,[records[j][1] for j in chosen],returns)
            updates+=1
        else:
            for _,item in records:
                if args.balance_travel:
                    at_goal=bool(item[0][item[5],-3])
                    idx=2 if not at_goal else 1 if item[7] else 0
                else:
                    is_work=item[7]!=0 and np.any(item[3][item[4]+item[7],-5:])
                    idx=2 if is_work else 1 if item[7] else 0
                if idx or rng.random()<.2:
                    groups[idx].append(item)
            for _ in range(6 if args.balance_travel else 2):
                quotas=(15,20,70) if args.balance_travel else (30,30,30)
                sampled=[g[j] for g,n in zip(groups,quotas) if g for j in rng.integers(len(g),size=n)]
                last_loss=optimize(model,opt,sampled)
                updates+=1
        if cursor%6 and cursor<stop and ticks<args.ticks and perf_counter()-start<args.seconds:
            continue
        settings=setup(args.size,args.preset,economy=args.economy)
        validation_seed=BALANCED_VALID if args.economy=="balanced" else VALID
        validation=summarize([play(settings,validation_seed+j,"learned",model=model.eval())[0]
                              for j in range(args.validation)])
        row=dict(episodes=cursor,ticks=ticks,transitions=transitions,updates=updates,loss=last_loss,
                 seconds=perf_counter()-start,phase=stage,validation=validation)
        history.append(row)
        key=(validation["success"],validation["escaped"],validation["survived"],-validation["hungry_ticks"])
        if args.economy=="balanced":
            key=(validation["success"],validation["escaped"]+.6*validation["key_delivery"],
                 validation["survived"],validation["returns_before_dusk"],
                 -validation["hungry_ticks"]-validation["exhausted_ticks"])
        improved=key>merit
        if improved:
            merit=key
        payload=dict(version=52,model=model.state_dict(),optimizer=opt.state_dict(),spec=spec,
                     progress=[cursor,ticks,transitions,updates],merit=list(merit),history=history,
                     rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),buffer=pack_buffer(groups))
        atomic_save(args.out/"last.pt",payload)
        if improved:
            # A small, reusable inference artifact. The last checkpoint also contains the exact resume state.
            atomic_save(args.out/"best.pt",dict(version=52,model=model.state_dict(),spec=spec,selection=row))
        save(args.out/"run.json",dict(spec=spec,history=history))
        print(json.dumps(row),flush=True)


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    trainer=sub.add_parser("train")
    trainer.add_argument("--algorithm",choices=("imitation","rl"),default="imitation")
    trainer.add_argument("--size",type=int,default=17,choices=(13,17,25,31))
    trainer.add_argument("--preset",choices=PRESETS,default="farming")
    trainer.add_argument("--economy",choices=ECONOMIES,default="legacy")
    trainer.add_argument("--seed",type=int,default=52)
    trainer.add_argument("--episodes",type=int,default=120)
    trainer.add_argument("--ticks",type=int,default=22000)
    trainer.add_argument("--seconds",type=float,default=200)
    trainer.add_argument("--validation",type=int,default=5)
    trainer.add_argument("--balance-travel",action="store_true",
                         help="Increase coverage of decisions with a navigable route during imitation")
    trainer.add_argument("--preserve-recovery-head",action="store_true",
                         help="Freeze the warm-started interaction and speech heads")
    trainer.add_argument("--initial",type=Path)
    trainer.add_argument("--resume",type=Path)
    trainer.add_argument("--out",type=Path,required=True)
    verify=sub.add_parser("verify")
    verify.add_argument("path",type=Path)
    for cmd in (sub.add_parser("match"),sub.add_parser("evaluate")):
        cmd.add_argument("--size",type=int,choices=(13,17,25,31),default=17)
        cmd.add_argument("--preset",choices=PRESETS,default="light")
        cmd.add_argument("--economy",choices=ECONOMIES,default="legacy")
        cmd.add_argument("--mode",choices=("classic","specialized","hidden"),default="specialized")
        cmd.add_argument("--population",type=int,choices=(4,5))
        cmd.add_argument("--runner",choices=TEAM,default="teacher")
        cmd.add_argument("--checkpoint",type=Path,default=CHECKPOINT)
        cmd.add_argument("--admin",choices=ADMINS,default="static")
        cmd.add_argument("--warden",choices=WARDENS,default="scripted")
        cmd.add_argument("--detector",choices=("heuristic","learned","random","none"),default="heuristic")
        cmd.add_argument("--seed",type=int,default=TEST)
        cmd.add_argument("--count",type=int,default=16)
        cmd.add_argument("--communication-off",action="store_true")
        cmd.add_argument("--no-farming",action="store_true")
        cmd.add_argument("--automatic-exit",action="store_true")
        cmd.add_argument("--single-key",action="store_true",help="Use historical key rules in Hidden Warden")
        cmd.add_argument("--homogeneous",action="store_true")
        cmd.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.command=="verify":
        verify52(json.loads(args.path.read_text(encoding="utf8")))
        print("Reconstructed V5.2 replay")
        return
    if args.command=="train":
        train(args)
        return
    rules=setup(args.size,args.preset,args.mode,args.population,economy=args.economy,communication=not args.communication_off,
                capabilities=not args.homogeneous,
                access_keys=2 if args.mode=="hidden" and not args.single_key else 1,
                explicit_unlock=not args.automatic_exit and args.preset!="navigation",
                farming=not args.no_farming and args.preset not in ("needs","navigation"))
    model=load52(args.checkpoint) if args.runner=="learned" else None
    start=perf_counter()
    if args.command=="match":
        row,record,_=play(rules,args.seed,args.runner,args.admin,args.warden,record=True,model=model,
                          detection=args.detector)
        save(args.out,record)
        print(json.dumps(row))
    else:
        rows=[play(rules,args.seed+i,args.runner,args.admin,args.warden,model=model,detection=args.detector)[0]
              for i in range(args.count)]
        result=dict(summary=summarize(rows),rows=rows,seconds=perf_counter()-start,rules=asdict(rules),
                    runner=args.runner,admin=args.admin,warden=args.warden,detector=args.detector,
                    checkpoint=str(args.checkpoint) if model else None)
        save(args.out,result)
        print(json.dumps(result["summary"]))


if __name__=="__main__":
    main()
