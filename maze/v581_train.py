"""Stratified bank, paired value fitting, and held-out full-game measurements."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .v4_match import save
from .v53 import init_worker, sha
from .v521 import TEAM
from .v57 import TEAM as BOUNDED
from .v58 import VALUE as PRIOR
from .v58_learning import actor
from .v581 import LABELS, ROOT, match, setup_arm
from .v581_agents import ARMS, FEATURES, INPUTS, SKILLS, UTILITY, SkillValue
from .v581_bank import PRESETS, SPLITS, manifest, probe

FINAL_BASE=5820000


def atomic(path,data):
    tmp=path.with_suffix(".tmp")
    save(tmp,data)
    tmp.replace(path)


def hashes():
    return {str(path):sha(path) for path in (TEAM,BOUNDED,PRIOR)}


def target(state):
    arrays=np.asarray([[[(np.nan if x is None else x) for x in v] for v in b["values"]]
                       for b in state["branches"]],np.float32)
    differences=arrays-arrays[:1]
    # A task completion never enters the target. All available longer horizons
    # are weighted, with a separate masked terminal-win component.
    order=[.12,.20,.68] if arrays.shape[1]==3 else [.08,.12,.25,.55] if arrays.shape[1]==4 else [.06,.09,.20,.22,.43]
    values=np.nan_to_num(differences[:,:,:4])
    main=np.einsum("nhi,h->ni",values,np.asarray(order,np.float32))
    terminal=differences[:,-1,4]
    seen=np.isfinite(terminal)
    return np.column_stack((main,np.nan_to_num(terminal))),seen


def flattened(rows,skills,split):
    return [(r["job"],s) for r in rows if r["job"]["skill"] in skills and
            r["job"]["split"]==split for s in r["states"]]


def bank_stats(rows):
    groups={}
    actions=Counter()
    for row in rows:
        j=row["job"]
        g=groups.setdefault("/".join(j[k] for k in ("split","preset","skill")),Counter())
        g["parents"]+=1
        for s in row["states"]:
            u=target(s)[0]@UTILITY
            g["states"]+=1
            g["alternatives"]+=len(u)-1
            g["positive"]+=int(np.sum(u[1:]>.06))
            g["negative"]+=int(np.sum(u[1:]<-.06))
            g["terminal_runs"]+=sum(b["terminal"] for b in s["branches"])
            g["branches"]+=len(u)
            actions.update(c[0] for c in s["candidates"])
    return dict(groups=groups,actions=actions,ticks=sum(r["ticks"] for r in rows),
                parents=len(rows),empty=sum(not r["states"] for r in rows))


def audit(model,items,margin=None):
    counters=Counter()
    breakdown=defaultdict(Counter)
    if margin is None:
        margin=model.margin
    for job,s in items:
        observed=target(s)[0]@UTILITY
        if model is None:
            selected=0
        else:
            scored=model.values(s["features"])@UTILITY
            selected=int(scored.argmax())
            if scored[selected]<margin:
                selected=0
        for group in (counters,breakdown[job["skill"]],breakdown[job["preset"]]):
            group["states"]+=1
            group["utility"]+=float(observed[selected])
            group["oracle"]+=float(observed.max())
            group["beneficial_available"]+=int(observed.max()>.06)
            group["beneficial_selected"]+=int(observed[selected]>.06)
            group["harmful_selected"]+=int(observed[selected]<-.06)
            group["selected"]+=int(selected>0)
    def rates(group):
        n=group["states"]
        return dict(group,mean=group["utility"]/n if n else None,
                    oracle_mean=group["oracle"]/n if n else None,
                    capture=group["utility"]/group["oracle"] if group["oracle"] else None)
    return dict(rates(counters),breakdown={k:rates(v) for k,v in breakdown.items()})


def fit_model(rows,arm,seed,epochs,path):
    skills=ARMS[arm]
    tr=flattened(rows,skills,"train")
    de=flattened(rows,skills,"dev")
    te=flattened(rows,skills,"audit")
    covered={j["skill"] for j,_ in tr}
    if not tr or not de or not te:
        return dict(status="insufficient_data",train=len(tr),dev=len(de),audit=len(te),
                    skills=sorted(covered))
    xs,base,ys,mask=[],[],[],[]
    for _,s in tr:
        y,terminal=target(s)
        for i,vec in enumerate(s["features"][1:],1):
            xs.append(vec)
            base.append(s["features"][0])
            ys.append(y[i])
            mask.append([1,1,1,1,int(terminal[i])])
    x=torch.tensor(xs,dtype=torch.float32)
    x0=torch.tensor(base,dtype=torch.float32)
    y=torch.tensor(np.asarray(ys),dtype=torch.float32)
    valid=torch.tensor(mask,dtype=torch.float32)
    torch.manual_seed(seed)
    generator=torch.Generator().manual_seed(seed)
    model=SkillValue()
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.008)
    scale=torch.tensor([1.,1.,.30,.25,1.2])
    best=None
    state=None
    curve=[]
    updates=0
    stale=0
    for epoch in range(epochs):
        model.train()
        losses=[]
        for j in torch.randperm(len(x),generator=generator).split(64):
            pred=model(x[j])-model(x0[j])
            delta=torch.nn.functional.smooth_l1_loss(pred/scale,y[j]/scale,beta=.3,reduction="none")
            loss=(delta*valid[j]).sum()/valid[j].sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            losses.append(float(loss.detach()))
            updates+=1
        model.eval()
        margins=(.025,.05,.09,.15,.24)
        rewards=[dict(audit(model,de,m),margin=m) for m in margins]
        winner=max(rewards,key=lambda a:(a["mean"],-a["harmful_selected"],a["margin"]))
        curve.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),dev=winner))
        score=(winner["mean"],-winner["harmful_selected"],winner["margin"])
        if best is None or score>(best["mean"],-best["harmful_selected"],best["margin"]):
            best=dict(winner,epoch=epoch+1)
            state=deepcopy(model.state_dict())
            stale=0
        else:
            stale+=1
        if stale>=12:
            break
    model.load_state_dict(state)
    model.margin=best["margin"]
    stats=dict(status="fitted",arm=arm,seed=seed,updates=updates,alternatives=len(x),
               skills=sorted(covered),dev=best,audit=audit(model,te),curve=curve,
               train_states=len(tr),real_terminal_targets=int(valid[:,-1].sum()))
    atomic(path,dict(schema=581,inputs=INPUTS,margin=model.margin,stats=stats,
                     model={k:t.tolist() for k,t in model.state_dict().items()}))
    return {k:v for k,v in stats.items() if k!="curve"}


def collect(args):
    jobs=manifest(args.repeats)
    if args.only_skill:
        jobs=[dict(j,recipe=args.recipe) for j in jobs if j["skill"]==args.only_skill]
    if args.seed_offset:
        jobs=[dict(j,seed=j["seed"]+args.seed_offset) for j in jobs]
    start=perf_counter()
    previous=json.loads(args.out.read_text(encoding="utf-8")) if args.resume else {}
    rows=previous.get("rows",[])
    inputs=hashes()
    if previous and (previous["hashes"]!=inputs or [r["job"] for r in rows]!=jobs[:len(rows)]):
        raise ValueError("Resume requires the same completed scenario prefix and policy hashes")
    elapsed=previous.get("seconds",0.)
    def persist():
        atomic(args.out,dict(rows=rows,manifest=jobs,hashes=inputs,feature_count=INPUTS,additional_features=FEATURES,
                             seconds=elapsed+perf_counter()-start,summary=bank_stats(rows)))
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for k in range(len(rows),len(jobs),args.workers):
            spent=perf_counter()-start
            if spent>=args.seconds or spent+elapsed>=args.total_seconds:
                break
            rows.extend(pool.map(probe,jobs[k:k+args.workers]))
            if len(rows)%12<args.workers:
                print("Bank",len(rows),"/",len(jobs),flush=True)
                persist()
    persist()
    summary=bank_stats(rows)
    print("Bank finished",summary["parents"],"parents",summary["ticks"],"ticks",flush=True)


def full_job(job):
    seed,preset,arm,admin=job
    rules=setup_arm(arm,preset)
    row,_=match(seed,rules,actor(),arm,admin)
    return dict(row,job=list(job))


def eval_summary(rows):
    groups=defaultdict(Counter)
    measures=("success","survived","escaped","key_delivery","active_ticks","hunger_blocks","energy_blocks",
              "packed","food_consumed_carried","food_transfers","food_requests","food_recoveries","food_wasted",
              "mission_escorts","escort_steps","escort_proposed","escort_accepted","cancellations","rejections",
              "shift","reroutes","admin_return","ticks")
    for r in rows:
        key="/".join(r["job"][1:])
        g=groups[key]
        g["n"]+=1
        g["all_at_sunset"]+=int(r["alive_at_sunset"]==5)
        g["all_at_unlock"]+=int(r["alive_at_unlock"]==5)
        for f in measures:
            g[f]+=r[f]
    return groups


def evaluate(args):
    jobs=[(args.seed+i+1000*j,preset,arm,admin) for i in range(args.count)
          for j,preset in enumerate(args.preset) for arm,admin in product(args.arm,args.admin)]
    start=perf_counter()
    rows=json.loads(args.out.read_text(encoding="utf-8"))["rows"] if args.resume else []
    if [r["job"] for r in rows]!=[list(j) for j in jobs[:len(rows)]]:
        raise ValueError("Resume configuration differs")
    def persist():
        atomic(args.out,dict(rows=rows,planned=len(jobs),summary=eval_summary(rows),seconds=perf_counter()-start))
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for k in range(len(rows),len(jobs),args.workers):
            if perf_counter()-start>=args.seconds:
                break
            rows.extend(pool.map(full_job,jobs[k:k+args.workers]))
            if len(rows)%16<args.workers:
                print("Evaluation",len(rows),"/",len(jobs),flush=True)
                persist()
    persist()


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("collect","fit","evaluate"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bank",type=Path)
    p.add_argument("--arm",nargs="+",choices=LABELS,default=["e6"])
    p.add_argument("--preset",nargs="+",choices=PRESETS,default=list(PRESETS))
    p.add_argument("--admin",nargs="+",default=["static"])
    p.add_argument("--seconds",type=float,default=600)
    p.add_argument("--total-seconds",type=float,default=14400)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--only-skill",choices=SKILLS)
    p.add_argument("--seed-offset",type=int,default=0)
    p.add_argument("--recipe",choices=("targeted","relay"),default="targeted")
    p.add_argument("--extra-bank",type=Path,nargs="*",default=[])
    p.add_argument("--suffix",default="")
    p.add_argument("--seed",type=int,default=FINAL_BASE)
    p.add_argument("--count",type=int,default=22)
    p.add_argument("--epochs",type=int,default=44)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if args.stage=="collect":
        collect(args)
    elif args.stage=="evaluate":
        evaluate(args)
    else:
        rows=json.loads(args.bank.read_text(encoding="utf-8"))["rows"]
        for extra in args.extra_bank:
            rows.extend(json.loads(extra.read_text(encoding="utf-8"))["rows"])
        if len({r["job"]["seed"] for r in rows})!=len(rows):
            p.error("Paired banks overlap parent scenario seeds")
        summary={}
        for arm in args.arm:
            summary[arm]=fit_model(rows,arm,args.seed,args.epochs,ROOT/(arm+args.suffix+".json"))
            result=summary[arm]
            print(arm,result["status"],"dev",result.get("dev",{}).get("mean"),
                  "audit",result.get("audit",{}).get("mean"),flush=True)
        atomic(args.out,summary)


if __name__=="__main__":
    main()
