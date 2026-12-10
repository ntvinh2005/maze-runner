"""Cost-aware Administrator training on legal paired edits in the current world."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .v3 import atomic_save
from .v4_layout import flood
from .v4_match import save
from .v4_world import manhattan
from .v521 import TEAM
from .v52_agents import load52
from .v52_match import play,setup
from .v53 import init_worker,sha,snapshot,worker_policy

ADMIN_PATH=Path("artifacts/v53-training/administrator/best.pt")
WIDTH=23


def geometry(w,board,active):
    exit_dist=flood(board,w.layout.exit)
    glade=flood(board,(w.rules.size//2,)*2)
    path=[exit_dist[p] for _,p in active]
    deliveries=[exit_dist[p] for i,p in active if w.has_key(i)]
    for key in w.ground_keys():
        to_key=flood(board,key)
        deliveries.append(min(to_key[p] for _,p in active)+exit_dist[key])
    deliveries.sort()
    if w.opened or not deliveries:
        deliveries=[path[0]]
    return np.asarray([min(deliveries),max(deliveries),len(deliveries),
                       np.mean(path),max(path),np.mean([glade[p] for _,p in active])],np.float32)/w.rules.size


def admin_rows(w,legal):
    active=[(i,p) for i,p in enumerate(w.positions) if w.active(i)]
    n=w.rules.size
    old=geometry(w,w.board,active)
    rows=np.zeros((len(legal),WIDTH),np.float32)
    rows[:,:13]=(float(w.night),w.tick/w.rules.horizon,w.budget/max(1,w.rules.budget),
                 len(active)/len(w.positions),sum(w.escaped)/len(w.positions),float(w.opened),
                 len(w.ground_keys())/2,sum(w.has_key(i) for i,_ in active)/2,len(w.creatures)/8,*old[:4])
    for j,pair in enumerate(legal[1:],1):
        a,b=pair
        board=w.board.copy()
        board[a],board[b]=1,0
        rows[j,13:21]=(1,w.rules.edit_cost*4,*(geometry(w,board,active)-old))
        rows[j,21]=min(manhattan(b,p) for _,p in active)/n
        rows[j,22]=min((manhattan(b,c.pos)/n for c in w.creatures),default=1.)
    return rows


def teacher_index(rows):
    scores=rows[:,15]*.9+rows[:,16]*.13+rows[:,18]*.55+rows[:,19]*.22-rows[:,14]*.12
    scores[0]=.018
    return int(scores.argmax())


class Administrator53(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(WIDTH,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.score=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        self.value=nn.Linear(32,1)

    def forward(self,rows,legal):
        tokens=self.embed(rows)
        pooled=(tokens*legal.unsqueeze(-1)).sum(-2)/legal.sum(-1,keepdim=True)
        context=pooled.unsqueeze(-2).expand_as(tokens)
        logits=self.score(torch.cat((tokens,context),-1)).squeeze(-1)
        return logits.masked_fill(~legal,-torch.inf),self.value(pooled).squeeze(-1)


def load_admin(path):
    payload=torch.load(path,map_location="cpu",weights_only=True)
    if payload["version"]!=53 or payload["faction"]!="administrator":
        raise ValueError("Expected a V5.3 Administrator checkpoint")
    model=Administrator53()
    model.load_state_dict(payload["model"])
    return model.eval()


class AdminController:
    def __init__(self,model=None,sample=False):
        self.model=model
        self.sample=sample
        self.records=[]
        self.opportunities=0

    def __call__(self,w,legal,rng):
        self.opportunities+=1
        if len(legal)<2:
            return 0
        rows=admin_rows(w,legal)
        expert=teacher_index(rows)
        if self.model is None:
            return expert
        with torch.inference_mode():
            logits,value=self.model(torch.from_numpy(rows),torch.ones(len(rows),dtype=torch.bool))
            prob=logits.softmax(-1).numpy()
        chosen=int(rng.choice(len(rows),p=prob/prob.sum())) if self.sample else int(prob.argmax())
        self.records.append((rows,chosen,float(logits.log_softmax(-1)[chosen]),float(value),expert,w.tick))
        return chosen


def admin_job(job):
    rules,seed,runner_weights,admin_weights,label,deadline=job
    runner=worker_policy("team",runner_weights)
    model=Administrator53().eval() if admin_weights is not None else None
    if model is not None:
        model.load_state_dict({key:torch.from_numpy(t) for key,t in admin_weights.items()})
    custom=label in ("train","learned","multi-geometry")
    controller=AdminController(model,sample=label=="train") if custom else None
    row,_,_=play(rules,seed,"learned","static" if custom else label,warden="scripted",
                 model=runner,admin_decider=controller,deadline=deadline)
    if controller is None:
        return row,[],0
    if row.get("truncated"):
        return row,[],controller.opportunities
    terminal=1. if not row["success"] else -1.
    records=[]
    for j,(rows,chosen,logp,value,expert,tick) in enumerate(controller.records):
        cost=sum(r[1]!=0 for r in controller.records[j:])*rules.edit_cost
        reward=terminal*.998**max(0,row["ticks"]-tick-1)-cost
        records.append((rows,chosen,logp,value,expert,reward))
    return row,records,controller.opportunities


def update(model,opt,records,rng):
    width=max(len(e[0]) for e in records)
    rows=torch.zeros(len(records),width,WIDTH)
    valid=torch.zeros(len(records),width,dtype=torch.bool)
    for i,rec in enumerate(records):
        rows[i,:len(rec[0])]=torch.from_numpy(rec[0])
        valid[i,:len(rec[0])]=True
    col=lambda k:torch.tensor([r[k] for r in records])
    adv=col(5)-col(3)
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-5)
    scores=[]
    for _ in range(2):
        idx=torch.from_numpy(rng.permutation(len(records)))
        logits,value=model(rows[idx],valid[idx])
        dist=torch.distributions.Categorical(logits=logits)
        ratio=(dist.log_prob(col(1)[idx])-col(2)[idx]).exp()
        loss=-torch.minimum(ratio*adv[idx],ratio.clamp(.85,1.15)*adv[idx]).mean()
        loss=loss+.35*F.smooth_l1_loss(value,col(5)[idx])+.24*F.cross_entropy(logits,col(4)[idx])-.005*dist.entropy().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),.65,error_if_nonfinite=True)
        opt.step()
        scores.append(float(loss.detach()))
    return float(np.mean(scores)),len(scores)


def performance(rows):
    return dict(episodes=len(rows),prevented=sum(not r["success"] for r in rows),
                escaped=float(np.mean([r["escaped"] for r in rows])),
                survival=float(np.mean([r["survived"] for r in rows])),
                edits=float(np.mean([r["shift"] for r in rows])),
                net=float(np.mean([r["admin_return"] for r in rows])))


def train(args,rules,runner,pool):
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    model=Administrator53()
    opt=torch.optim.Adam(model.parameters(),lr=.0008)
    decisions=opportunities=ticks=episode=updates=0
    elapsed=0.
    history=[]
    best=-float("inf")
    spec=dict(runner_sha=sha(args.runner),rules=asdict(rules),seed=args.seed)
    if args.resume:
        prev=torch.load(args.resume,map_location="cpu",weights_only=True)
        if prev["spec"]!=spec:
            raise ValueError("Administrator resume settings differ")
        model.load_state_dict(prev["model"])
        opt.load_state_dict(prev["optimizer"])
        rng.bit_generator.state=prev["rng"]
        torch.set_rng_state(prev["torch_rng"])
        decisions,opportunities,ticks,episode,updates=prev["progress"]
        elapsed,history,best=prev["seconds"],prev["history"],prev["best"]
    start=perf_counter()
    deadline=start+args.seconds
    args.out.mkdir(parents=True,exist_ok=True)
    while decisions<args.decisions and perf_counter()<deadline:
        weights=snapshot(model)
        jobs=[(rules,6_500_000+args.seed*10000+episode+j,runner,weights,"train",deadline)
              for j in range(args.rollouts)]
        episode+=len(jobs)
        items=[]
        for row,record,seen in pool.map(admin_job,jobs):
            opportunities+=seen
            ticks+=row["ticks"]
            items.extend(record)
        if not items:
            if not history:
                save(args.out/"availability.json",dict(opportunities=opportunities,legal_non_noop=0,
                     episodes=episode,rules=asdict(rules),runner_sha=sha(args.runner)))
                print(f"No editable decisions in the first {episode} episodes ({opportunities} opportunities).",flush=True)
            break
        decisions+=len(items)
        loss,count=update(model,opt,items,rng)
        updates+=count
        result=dict(batch=len(history)+1,decisions=decisions,opportunities=opportunities,episode=episode,
                    ticks=ticks,updates=updates,loss=loss,elapsed=elapsed+perf_counter()-start)
        if (len(history)%4==0 or decisions>=args.decisions) and deadline-perf_counter()>4:
            validation=[(rules,5_826_000+j,runner,snapshot(model),"learned",deadline) for j in range(args.count)]
            rows=[r for r,_,_ in pool.map(admin_job,validation) if not r.get("truncated")]
            if len(rows)==args.count:
                result["validation"]=performance(rows)
        history.append(result)
        qualified=result.get("validation",{}).get("net",-float("inf"))
        improved=qualified>best
        if improved:
            best=qualified
        payload=dict(version=53,faction="administrator",model=model.state_dict(),optimizer=opt.state_dict(),
                     spec=spec,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),history=history,best=best,
                     progress=[decisions,opportunities,ticks,episode,updates],seconds=result["elapsed"])
        atomic_save(args.out/"last.pt",payload)
        if improved:
            atomic_save(args.out/"best.pt",dict(version=53,faction="administrator",model=model.state_dict(),
                                              spec=spec,selection=result))
        save(args.out/"run.json",dict(spec=spec,history=history))
        print(decisions,"edits offered",updates,"updates",round(result["elapsed"],1),result.get("validation"),flush=True)


def evaluate(args,rules,runner,pool):
    labels=("static","random","geometry","delay","transferred","multi-geometry","learned")
    model=snapshot(load_admin(args.checkpoint)) if args.checkpoint else None
    groups={}
    if args.controls_from:
        controls=json.loads(args.controls_from.read_text(encoding="utf-8"))
        if controls["rules"]!=asdict(rules) or controls["runner_sha"]!=sha(args.runner):
            raise ValueError("Stored controls use different rules or frozen Runner weights")
        groups={k:g for k,g in controls["groups"].items() if k!="learned"}
        if any([r["seed"] for r in group["rows"]]!=list(range(args.seed,args.seed+args.count))
               for group in groups.values()):
            raise ValueError("Stored controls use different scenario seeds")
    for label in labels:
        if label in groups or label=="learned" and model is None:
            continue
        jobs=[(rules,args.seed+j,runner,model if label=="learned" else None,label,None) for j in range(args.count)]
        rows=[r for r,_,_ in pool.map(admin_job,jobs)]
        groups[label]=dict(summary=performance(rows),rows=rows)
        print(label,groups[label]["summary"],flush=True)
    paired={}
    if "learned" in groups:
        rng=np.random.default_rng([args.seed,611])
        for label in ("static","random","multi-geometry"):
            lhs,rhs=groups["learned"]["rows"],groups[label]["rows"]
            net=np.array([a["admin_return"]-b["admin_return"] for a,b in zip(lhs,rhs)])
            sample=rng.integers(len(net),size=(2000,len(net)))
            paired[label]=dict(net_difference=float(net.mean()),
                               bootstrap95=np.quantile(net[sample].mean(axis=1),[.025,.975]).tolist(),
                               only_learned_prevented=sum(not a["success"] and b["success"] for a,b in zip(lhs,rhs)),
                               only_baseline_prevented=sum(a["success"] and not b["success"] for a,b in zip(lhs,rhs)))
    save(args.out,dict(groups=groups,paired=paired,rules=asdict(rules),runner_sha=sha(args.runner)))


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("train","evaluate"))
    p.add_argument("--runner",type=Path,default=TEAM)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--controls-from",type=Path)
    p.add_argument("--resume",type=Path)
    p.add_argument("--preset",default="farming")
    p.add_argument("--two-keys",action="store_true")
    p.add_argument("--size",type=int,default=17,choices=(13,17,25,31))
    p.add_argument("--training-modules",action="store_true")
    p.add_argument("--decisions",type=int,default=2000)
    p.add_argument("--seconds",type=float,default=900)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--rollouts",type=int,default=12)
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--seed",type=int,default=77)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if min(args.decisions,args.seconds,args.workers,args.rollouts,args.count)<1:
        p.error("Administrator budgets must be positive")
    rules=setup(args.size,args.preset,"hidden" if args.two_keys else "specialized",
                economy="balanced",access_keys=2 if args.two_keys else 1,training_modules=args.training_modules)
    runner=snapshot(load52(args.runner))
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        (train if args.task=="train" else evaluate)(args,rules,runner,pool)


if __name__=="__main__":
    main()
