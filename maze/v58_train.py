"""Resumable CPU pilots and matched outcome evaluation for V5.8."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from .v4_match import save
from .v53 import init_worker
from .v57_train import fit
from .v58 import RESIDUAL, ROOT, VALUE, match
from .v58_admin import residual_values
from .v58_agents import MARGIN, WEIGHTS, WIDTH, PlanValue
from .v58_learning import actor, admin_probe, plan_probe, skill_probe
from .v58_world import setup58


def atomic_json(path,data):
    temporary=path.with_suffix(path.suffix+".tmp")
    save(temporary,data)
    temporary.replace(path)


def targets(state):
    data=np.asarray([b["values"] for b in state["branches"]])
    weight=[.18,.30,.52] if data.shape[1]==3 else [.12,.20,.28,.40]
    return np.einsum("nhi,h->ni",data-data[:1],weight).astype(np.float32)


def validate_plan(model,groups,margin=None):
    attained=[]
    totals=Counter()
    with torch.inference_mode():
        for state in groups:
            observed=targets(state)@WEIGHTS
            predicted=model.values(state["features"])@WEIGHTS
            who=int(predicted.argmax())
            if predicted[who]<(model.margin if margin is None else margin):
                who=0
            attained.append(float(observed[who]))
            totals["positive_selected"]+=int(observed[who]>.06)
            totals["negative_selected"]+=int(observed[who]<-.06)
            totals["negative_options_avoided"]+=int(who==0 and observed[1:].min()<-.06)
            totals["all_alternatives_worse"]+=int(observed[1:].max()<-.06)
            totals["chosen_"+state["actions"][who]]+=1
            totals["opportunities_with_positive"]+=int(observed[1:].max()>.06)
    return dict(mean=float(np.mean(attained)) if attained else 0.,states=len(attained),**totals)


def train_plan(rows,epochs,model_seed,path):
    train=[s for r in rows if r["seed"]%5!=0 for s in r["states"]]
    dev=[s for r in rows if r["seed"]%10==0 for s in r["states"]]
    audit=[s for r in rows if r["seed"]%10==5 for s in r["states"]]
    feats=[]
    bases=[]
    outcomes=[]
    for s in train:
        a=np.asarray(s["features"],np.float32)
        feats.extend(a[1:])
        bases.extend([a[0]]*(len(a)-1))
        outcomes.extend(targets(s)[1:])
    if not feats or not dev:
        raise ValueError("Need training and held-out seed groups")
    x=torch.tensor(np.asarray(feats))
    baseline=torch.tensor(np.asarray(bases))
    y=torch.tensor(np.asarray(outcomes))
    torch.manual_seed(model_seed)
    rng=torch.Generator().manual_seed(model_seed)
    model=PlanValue()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.008)
    losses=[]
    best=None
    validation=None
    updates=0
    scale=torch.tensor([1.,1.,.28,.21])
    for epoch in range(epochs):
        model.train()
        batch_losses=[]
        for j in torch.randperm(len(y),generator=rng).split(64):
            pred=model(x[j])-model(baseline[j])
            loss=smooth_l1_loss(pred/scale,y[j]/scale,beta=.35)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            updates+=1
            batch_losses.append(float(loss.detach()))
        model.eval()
        candidates=[dict(validate_plan(model,dev,margin),margin=margin) for margin in (.025,.05,.08,.14)]
        report=max(candidates,key=lambda r:(r["mean"],r["margin"]))
        losses.append(dict(epoch=epoch+1,loss=float(np.mean(batch_losses)),validation=report))
        if validation is None or (report["mean"],report["margin"])>(validation["mean"],validation["margin"]):
            validation=dict(report,epoch=epoch+1)
            best=deepcopy(model.state_dict())
    summary=dict(train_choices=len(y),train_states=len(train),holdout=validation,updates=updates,curve=losses,
                 rollout_ticks=sum(r["ticks"] for r in rows),full_continuations=sum(
                     len(s["branches"]) for r in rows for s in r["states"] if len(s["horizons"])==4))
    model.load_state_dict(best)
    model.margin=validation["margin"]
    summary["audit"]=validate_plan(model,audit)
    atomic_json(path,dict(schema=58,model_seed=model_seed,margin=model.margin,summary=summary,
                          model={k:v.tolist() for k,v in model.state_dict().items()}))
    return {k:v for k,v in summary.items() if k!="curve"}


def train_admin(rows,path):
    train=[r for r in rows if r["eligible"] and r["seed"]%5!=0]
    dev=[r for r in rows if r["eligible"] and r["seed"]%5==0]
    xs=[]
    ys=[]
    for r in train:
        base=r["named"]["timed"]
        for k,out in enumerate(r["outcomes"]):
            if k!=base:
                xs.append(np.asarray(r["features"][k])-r["features"][base])
                ys.append(out["value"]-r["outcomes"][base]["value"])
    if not xs or not dev:
        raise ValueError("Need training and held-out legal windows")
    weights=np.asarray(fit(xs,ys))
    sensitivity={}
    # Only branches actually simulated can be compared on the development menu.
    for scale in (0.,.10,.20,.35,.50):
        delta=[]
        changed=0
        for r in dev:
            timed=np.asarray(r["timed"])
            ref=r["named"]["timed"]
            choice=int((timed+scale*residual_values(np.asarray(r["features"]),timed,weights)).argmax())
            delta.append(r["outcomes"][choice]["value"]-r["outcomes"][ref]["value"])
            changed+=choice!=ref
        sensitivity[scale]=dict(mean=float(np.mean(delta)),changed=changed)
    scale=max(sensitivity,key=lambda s:(sensitivity[s]["mean"],-s))
    # Keep the smallest nonzero residual as an explicitly experimental arm when
    # the holdout does not justify changing the Timed reference.
    experimental_scale=scale or .10
    summary=dict(train_choices=len(xs),train_windows=len(train),holdout_windows=len(dev),
                 all_simulated=sum(len(r["outcomes"]) for r in train+dev),
                 stages=dict(Counter(r["stage"] for r in train+dev)),
                 first_executed=sum(o["first_executed"] for r in train+dev for o in r["outcomes"]),
                 later_warnings=sum(o["later_warnings"] for r in train+dev for o in r["outcomes"]),
                 selected_scale=scale,experimental_scale=experimental_scale,sensitivity=sensitivity)
    atomic_json(path,dict(schema=58,weights=weights.tolist(),scale=experimental_scale,summary=summary))
    return summary


def work(job):
    kind,seed,*args=job
    if kind=="plan":
        return plan_probe(seed,args[0])
    if kind=="admin":
        return admin_probe(seed)
    if kind=="skills":
        return skill_probe(seed,args[0])
    runner,preset,admin,warden=args
    hidden=kind=="warden"
    rules=setup58(preset,mode="hidden" if hidden else "specialized",access_keys=2 if hidden else 1)
    row,_=match(seed,rules,actor(),runner,admin,warden)
    return row


def match_summary(rows):
    groups={}
    fields=("success","survived","escaped","key_delivery","plans","joint_plans","rejections","cancellations",
            "cancelled","food_transfers","packed","escorted","relayed","reroutes","shift","admin_return",
            "all_alive","no_escape","non_exposure","saboteur_win","exposed","ticks")
    for row in rows:
        key="/".join(row["job"][2:])
        group=groups.setdefault(key,Counter())
        group["n"]+=1
        for field in fields:
            group[field]+=row[field]
    return groups


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("track",choices=("plan","skills","admin","evaluate","warden"))
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seconds",type=float,default=400.)
    p.add_argument("--epochs",type=int,default=44)
    p.add_argument("--model-seed",type=int,default=5817)
    p.add_argument("--runner",nargs="+",default=["d0","d1","d2","d3"])
    p.add_argument("--preset",nargs="+",default=["farming","light"])
    p.add_argument("--admin",nargs="+",default=["static"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--fit-only",action="store_true")
    p.add_argument("--extra-bank",type=Path,nargs="*",default=[])
    a=p.parse_args()
    if a.fit_only:
        bank=json.loads(a.out.read_text(encoding="utf-8"))
        if bank["track"]!=a.track or a.track not in ("plan","admin"):
            p.error("Fit-only requires a saved plan or Administrator bank")
        if a.track=="plan":
            rows=bank["rows"]
            for extra in a.extra_bank:
                loaded=json.loads(extra.read_text(encoding="utf-8"))
                if loaded["track"] not in ("plan","skills"):
                    p.error("Extra banks must contain plan or skill branches")
                rows=[*rows,*loaded["rows"]]
            print(train_plan(rows,a.epochs,a.model_seed,a.model or VALUE),flush=True)
        else:
            print(train_admin(bank["rows"],a.model or RESIDUAL),flush=True)
        return
    start=perf_counter()
    seeds=range(a.seed,a.seed+a.count)
    if a.track in ("plan","skills"):
        jobs=[(a.track,seed,a.preset[seed%len(a.preset)]) for seed in seeds]
    elif a.track=="admin":
        jobs=[("admin",seed) for seed in seeds]
    else:
        wardens=("mimic","passive","scripted","learned") if a.track=="warden" else ("scripted",)
        jobs=[(a.track,seed,runner,preset,admin,warden) for seed in seeds for preset in a.preset
              for runner in a.runner for admin in a.admin for warden in wardens]
    past=json.loads(a.out.read_text(encoding="utf-8")) if a.resume else {}
    rows=past.get("rows",[])
    if [r["job"] for r in rows]!=[list(job) for job in jobs[:len(rows)]]:
        p.error("Resume requires the same experiment prefix")
    def persist(summary=None):
        atomic_json(a.out,dict(track=a.track,rows=rows,planned=len(jobs),summary=summary,
                               seconds=past.get("seconds",0)+perf_counter()-start))
    with ProcessPoolExecutor(a.workers,initializer=init_worker) as pool:
        for i in range(len(rows),len(jobs),a.workers):
            if perf_counter()-start>=a.seconds:
                break
            batch=jobs[i:i+a.workers]
            rows.extend(dict(r,job=list(job)) for job,r in zip(batch,pool.map(work,batch)))
            if len(rows)%12<a.workers:
                persist()
                print(a.track,len(rows),"/",len(jobs),flush=True)
    if a.track=="plan":
        summary=train_plan(rows,a.epochs,a.model_seed,a.model or VALUE)
    elif a.track=="admin":
        summary=train_admin(rows,a.model or RESIDUAL)
    elif a.track=="skills":
        summary=dict(states=sum(len(r["states"]) for r in rows),
                     branches=sum(len(s["branches"]) for r in rows for s in r["states"]),
                     ticks=sum(r["ticks"] for r in rows))
    else:
        summary=match_summary(rows)
    persist(summary)
    print(summary,flush=True)


if __name__=="__main__":
    main()
