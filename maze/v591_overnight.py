"""Bounded V5.9.1 learning comparisons and independent overnight continuation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from time import perf_counter, time
import json
import os
import signal

import numpy as np
import torch

from .v53 import init_worker
from .v591 import load_actor, match
from .v591_actor import FactorPolicy, SCHEMA
from .v591_panel import ARMS, atomic_json
from .v591_survival import LEVELS, critic_for, path_digest, survival_job, survival_rules
from .v591_train import atomic_checkpoint, optimize, rollout

ROOT=Path("artifacts/v591/survival-learning")
PARENT=ARMS["250k"]
VERSION=1
TACTICS={"tactics":"hunger"}
CURRENT={**TACTICS,"commitments":True,"review":True,"probe_temperature":1.55}
BASE_SEED=161_591_000
STOPPED=False


def stop_signal(*_):
    global STOPPED
    STOPPED=True


def stopped(root,deadline):
    return STOPPED or (root/"stop-training").exists() or perf_counter()>=deadline


def process_alive(pid):
    if os.name=="nt":
        from ctypes import WinDLL, wintypes
        kernel=WinDLL("kernel32",use_last_error=True)
        kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes=(wintypes.HANDLE,wintypes.DWORD)
        kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
        handle=kernel.OpenProcess(0x00100000,False,pid)
        if handle:
            try:
                return kernel.WaitForSingleObject(handle,0)==258
            finally:
                kernel.CloseHandle(handle)
        return False
    try:
        os.kill(pid,0)
    except ProcessLookupError:
        return False
    return True


@contextmanager
def exclusive(root):
    root.mkdir(parents=True,exist_ok=True)
    lock=root/"writer.lock"
    if lock.is_file():
        owner=int(lock.read_text(encoding="ascii"))
        if process_alive(owner):
            raise RuntimeError(f"Training directory is already in use by PID {owner}")
        lock.unlink()
    # An exclusive open prevents competing trainers. Graceful exits remove it.
    with lock.open("x",encoding="ascii") as handle:
        handle.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink()


def scenarios(seed=BASE_SEED,small=False):
    strata=((17,"single",2),(25,"single",2),(25,"light",2),(31,"light",2)) if small else (
        (17,"farming",2),(25,"farming",2),(17,"single",3),(25,"single",3),
        (31,"single",2),(25,"light",2),(31,"light",2))
    return [(seed+1009*k+89*j,size,preset) for k,(size,preset,count) in enumerate(strata)
            for j in range(count)]


def evaluation(job):
    label,path,variant,mode,case=job
    seed,size,preset=case
    start=perf_counter()
    policy,config=load_actor(Path(path)) if path else (None,{})
    row,_=match(seed,survival_rules(size,preset),"born-learned" if path else "born-c2",
                model=policy,temperature=config.get("temperature",.55),interval=config.get("interval",4),
                experiment=variant,audit=True,sample=mode=="sampled")
    keys=("survived","escaped","all_escaped","key_delivery","key_discovered","exit_discovered",
          "ticks","hit","detect","night_lockouts","recoveries","hungry_ticks","coverage","active_ticks",
          "food_consumed_carried","executed","opportunities","learned")
    return {**{k:row[k] for k in keys if k in row},"arm":label,"size":size,"preset":preset,
            "seed":seed,"mode":mode,"wall_seconds":perf_counter()-start}


def panel(pool,root,name,arms,cases,mode="sampled",deadline=float("inf")):
    path=root/(name+".json")
    jobs=[(label,str(checkpoint) if checkpoint else None,variant,current,case)
          for case in cases for label,checkpoint,variant in arms
          for current in (("greedy",) if not checkpoint else
                          (("greedy","sampled") if mode=="both" else (mode,)))]
    manifest={"schema":VERSION,"jobs":jobs,"parents":{label:path_digest(checkpoint)
              for label,checkpoint,_ in arms if checkpoint}}
    # Identity must match every row saved previously.
    manifest=json.loads(json.dumps(manifest))
    rows=[]
    if path.exists():
        prior=json.loads(path.read_text(encoding="utf-8"))
        if prior["design"]!=manifest:
            raise ValueError(f"Changed evaluation definition for {path}")
        rows=prior["rows"]
    seen={(r["arm"],r["mode"],r["seed"]) for r in rows}
    pending=[j for j in jobs if (j[0],j[3],j[4][0]) not in seen]
    start=perf_counter()
    for index in range(0,len(pending),8):
        if stopped(root,deadline):
            break
        for row in pool.map(evaluation,pending[index:index+8]):
            rows.append(row)
            atomic_json(path,dict(design=manifest,rows=rows,seconds=perf_counter()-start))
            print("panel",name,len(rows),len(jobs),row["arm"],row["preset"],row["escaped"],flush=True)
    return rows


def final_scenarios():
    strata=((25,"farming",15),(31,"farming",15),(25,"light",15),(31,"light",15),(41,"light",4))
    return [(BASE_SEED+2_000_000+1009*k+89*j,size,preset)
            for k,(size,preset,count) in enumerate(strata) for j in range(count)]


def score(rows,label,mode="sampled",presets=None):
    subset=[r for r in rows if r["arm"]==label and r["mode"]==mode and
            (presets is None or r["preset"] in presets)]
    return dict(n=len(subset),full=sum(r["all_escaped"] for r in subset),
                escape=sum(r["escaped"] for r in subset),delivery=sum(r["key_delivery"] for r in subset),
                death=sum(5-r["survived"] for r in subset))


def credible(reference,candidate):
    if reference["n"]<6 or reference["n"]!=candidate["n"]:
        return False
    return (candidate["full"]>=reference["full"]-1 and candidate["death"]<=reference["death"]+3
            and candidate["delivery"]>=reference["delivery"]-1 and
            (candidate["full"]>reference["full"] or candidate["escape"]>=reference["escape"]+2
             or candidate["delivery"]>reference["delivery"] or candidate["death"]<=reference["death"]-3))


def rich_optimizer(actor,critic,check,lr,kind):
    optim=torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=lr)
    former=check["config"].get("critic_schema","aggregate-1")
    if former==kind:
        critic.load_state_dict(check["critic"])
        optim.load_state_dict(check["optimizer"])
        return optim,"exact optimizer and critic restoration"
    fresh=optim.state_dict()
    old=check["optimizer"]
    previous=old["param_groups"][0]["params"]
    current=fresh["param_groups"][0]["params"]
    for before,after in zip(previous[:len(list(actor.parameters()))],current):
        if before in old["state"]:
            fresh["state"][after]=old["state"][before]
    optim.load_state_dict(fresh)
    return optim,"actor Adam slots restored; new critic and critic Adam slots initialized"


def train_arm(pool,root,label,parent,kind,target,deadline,experiment,level,batch,lam=.99):
    dest=root/(label+".pt")
    local=dest.exists()
    source=dest if local else parent
    check=torch.load(source,weights_only=True,map_location="cpu")
    actor=FactorPolicy()
    actor.load_state_dict(check["actor"])
    torch.manual_seed(5917)
    critic=critic_for(kind)
    conf={**check["config"],"stage":"survival","critic_schema":kind,"experiment":experiment,
          "observation_schema":2 if experiment.get("commitments") else 1,
          "survival_level":level,"seed":5917,"gae":lam,"epochs":1,"limit":0,"batch":batch}
    if local and check["config"]!=conf:
        raise ValueError("Resume configuration differs from the committed model")
    optim,migration=rich_optimizer(actor,critic,check,conf["lr"],kind)
    torch.set_rng_state(check["torch_rng"])
    rng=np.random.default_rng()
    rng.bit_generator.state=json.loads(check["numpy_rng"])
    ticks,updates,jobs=(check[k] for k in ("ticks","updates","jobs"))
    history=check.get("manifest",[]).copy()
    start_ticks=ticks
    experiment_jobs=check.get("experiment_jobs",0)
    # Separate learning arms deliberately share a seed stream for matched
    # comparisons. Continuations inherit only the selected arm's counter.
    ancestral_seconds=check["seconds"]
    launch=perf_counter()
    previous_batch=launch
    origin=check["origin"] if local else dict(parent=str(parent),sha256=path_digest(parent),
                                             ticks=check["ticks"],migration=migration)
    print(label,migration,start_ticks,"target",target,flush=True)
    while ticks<target and not stopped(root,deadline):
        weights={k:v.detach().cpu() for k,v in actor.state_dict().items()}
        designs=[survival_job(conf["seed"],experiment_jobs+j,level) for j in range(batch)]
        done=list(pool.map(rollout,[(case,weights,conf,deadline,reset) for case,reset in designs]))
        added=sum(r["ticks"] for r in done)
        if not added:
            break
        operations,loss=optimize(actor,critic,optim,done,rng,conf)
        if not operations or not all(np.isfinite(x) for x in loss.values()) or not all(
                torch.isfinite(x).all() for network in (actor,critic) for x in network.state_dict().values()):
            raise FloatingPointError(f"{label} failed optimizer check; previous checkpoint retained")
        previous=ticks
        ticks+=added
        jobs+=len(done)
        experiment_jobs+=len(done)
        updates+=operations
        row=[{k:v for k,v in r.items() if k not in ("states","rewards","samples")}|
             dict(reward=float(r["rewards"].sum()),agent_samples=len(r["samples"])) for r in done]
        now=perf_counter()
        report=dict(ticks=ticks,updates=updates,jobs=jobs,seconds=ancestral_seconds+now-launch,
                    runs=row,**loss)
        history.append(report)
        state=dict(schema=SCHEMA,config=conf,actor=actor.state_dict(),critic=critic.state_dict(),
                   optimizer=optim.state_dict(),ticks=ticks,jobs=jobs,updates=updates,seconds=report["seconds"],
                   experiment_jobs=experiment_jobs,manifest=history,origin=origin,
                   numpy_rng=json.dumps(rng.bit_generator.state),torch_rng=torch.get_rng_state())
        atomic_checkpoint(dest,state)
        recovery=dest.with_suffix(f".recovery-{len(history)%3}.pt")
        temporary=recovery.with_suffix(".tmp")
        copyfile(dest,temporary)
        temporary.replace(recovery)
        for milestone in (275000,300000,350000,375000,400000,450000,500000,750000,1000000):
            if previous<milestone<=ticks:
                atomic_checkpoint(dest.with_suffix(f".{milestone}.pt"),state)
        atomic_json(dest.with_suffix(".json"),dict(config=conf,origin=origin,sha256=path_digest(dest),manifest=history))
        # Permit future eval phases to reuse completed arms without extra training.
        rate=added/max(.001,now-previous_batch)
        previous_batch=now
        status=dict(phase=label,pid=os.getpid(),current_checkpoint=str(dest),ticks=ticks,updates=updates,
                    jobs=jobs,target=target,level=level,additional=ticks-start_ticks,
                    rate=rate,eta_seconds=max(0,(target-ticks)/rate),remaining=max(0,deadline-now),updated=time(),
                    recent=dict(full=sum(r["full"] for r in row),delivery=sum(r["opened"] for r in row),
                                deaths=sum(r["deaths"] for r in row),reward=sum(r["reward"] for r in row)/len(row),
                                **loss))
        atomic_json(root/"status.json",status)
        print(json.dumps(status,allow_nan=False),flush=True)
    return dest if dest.exists() else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--seconds",type=int,default=28800)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--pilot",type=int,default=18000)
    p.add_argument("--target",type=int,default=500000)
    p.add_argument("--max-target",type=int,default=1000000)
    p.add_argument("--smoke",action="store_true",help="One short batch in an isolated directory")
    args=p.parse_args()
    if min(args.seconds,args.workers,args.batch,args.pilot)<1 or not 253215<=args.target<=args.max_target:
        p.error("Invalid run dimensions")
    init_worker()
    signal.signal(signal.SIGINT,stop_signal)
    signal.signal(signal.SIGTERM,stop_signal)
    if hasattr(signal,"SIGBREAK"):
        signal.signal(signal.SIGBREAK,stop_signal)
    root=args.root
    if args.smoke and root==ROOT:
        p.error("--smoke requires an isolated --root")
    start=perf_counter()
    deadline=start+args.seconds
    with exclusive(root), ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) as pool:
        atomic_json(root/"design.json",dict(schema=VERSION,
                    baselines={k:dict(path=str(ARMS[k]),sha256=path_digest(ARMS[k])) for k in
                               ("c2","initial","25k","50k","100k","250k")},
                    historical_panel="artifacts/v591/continuation/development-final.json",
                    experiment=CURRENT,training_seed=5917,development=scenarios(),
                    diagnostic=scenarios(BASE_SEED+18000,True),final_seed_namespace=BASE_SEED+2000000,
                    workers=args.workers,batch=args.batch,budget_seconds=args.seconds,
                    reward="unchanged V5.9 escape-only",actor_schema=SCHEMA,observation_schema=2,critic_schema=1))
        if args.smoke:
            train_arm(pool,root,"smoke",PARENT,"survival-1",253216,deadline,CURRENT,"single",args.batch)
            return
        atomic_json(root/"status.json",dict(phase="tactical-calibration",pid=os.getpid(),ticks=253215,
                                            updated=time(),remaining=args.seconds))
        diagnostic=scenarios(BASE_SEED+18000,True)
        controls=[(f"{label}-{variant}",path,TACTICS if variant=="corrected" else {})
                  for label,path in (("c2",None),("100k",ARMS["100k"]),("250k",PARENT))
                  for variant in ("classic","corrected")]
        records=panel(pool,root,"tactics",controls,diagnostic,deadline=deadline)
        compare=[(score(records,label+"-classic",mode),score(records,label+"-corrected",mode))
                 for label,mode in (("c2","greedy"),("100k","sampled"),("250k","sampled"))]
        corrected=any(a!=b for a,b in compare) and sum(b["death"]-a["death"] for a,b in compare)<=2 and sum(
                       b["escape"]-a["escape"] for a,b in compare)>=-2
        config=CURRENT if corrected else {**CURRENT,"tactics":"classic"}
        atomic_json(root/"tactics-selection.json",dict(corrected=corrected,metrics=compare))
        if stopped(root,deadline):
            return
        dev=scenarios()
        baseline=panel(pool,root,"frozen-development",[("250k",PARENT,config)],dev,"both",deadline)
        arms=[]
        for label,kind in (("aggregate","aggregate-1"),("rich","survival-1")):
            if stopped(root,deadline):
                break
            target=253215+args.pilot
            arm=train_arm(pool,root,label,PARENT,kind,target,deadline,config,"single",args.batch)
            if arm and not stopped(root,deadline):
                rows=panel(pool,root,label+"-development",[(label,arm,config)],dev,"both",deadline)
                arms.append((label,kind,arm,rows))
        normal=score(baseline,"250k",presets={"single","light"})
        qualified=[(l,k,p,r) for l,k,p,r in arms
                   if credible(normal,score(r,l,presets={"single","light"})) and
                   score(r,l,presets={"farming"})["full"]>=score(baseline,"250k",presets={"farming"})["full"]-1]
        outcome=dict(phase="not-qualified",pid=os.getpid(),criteria="paired survival progress and retained Farming",
                     baseline=normal,arms={l:score(r,l,presets={"single","light"}) for l,_,_,r in arms})
        if qualified and not stopped(root,deadline):
            label,kind,chosen,_=max(qualified,key=lambda x:(
                score(x[3],x[0],presets={"single","light"})["full"],
                score(x[3],x[0],presets={"single","light"})["escape"],
                score(x[3],x[0],presets={"single","light"})["delivery"],
                -score(x[3],x[0],presets={"single","light"})["death"]))
            atomic_json(root/"selection.json",dict(outcome,selected=label,checkpoint=str(chosen),
                                                  accuracy="shared team GAE, no contribution estimator"))
            first=min(args.target,375000)
            continuation=train_arm(pool,root,"selected",chosen,kind,first,deadline,config,"single",args.batch)
            if continuation and not stopped(root,deadline):
                result=panel(pool,root,"selected-mid-development",[("selected",continuation,config)],dev,"both",deadline)
                mid=score(result,"selected",presets={"single","light"})
                if first==args.target or credible(normal,mid):
                    level="single"
                    if first<args.target:
                        if score(result,"selected",presets={"single"})["full"]>=2:
                            next_cases=[(s,size,"day-threat") for s,size,preset in dev if preset=="single"]
                            next_rows=panel(pool,root,"day-threat-feasibility",
                                            [("selected",continuation,config)],next_cases,deadline=deadline)
                            next_result=score(next_rows,"selected")
                            if next_result["n"]>=8 and next_result["delivery"]>=4 and next_result["escape"]>=6:
                                level="day-threat"
                        continuation=train_arm(pool,root,"selected-main",continuation,kind,args.target,
                                               deadline,config,level,args.batch)
                    if continuation and not stopped(root,deadline):
                        final=panel(pool,root,"selected-target-development",[("target",continuation,config)],dev,"both",deadline)
                        previous=score(final,"target",presets={"single","light"})
                        outcome.update(phase="target-evaluated",selected=str(continuation),
                                       development=previous)
                        for milestone in (750000,1000000):
                            if (milestone<=args.target or milestone>args.max_target or stopped(root,deadline)
                                    or not credible(mid,previous) or not credible(normal,previous)
                                    or score(final,"target",presets={"light"})["escape"]<3):
                                break
                            longer=train_arm(pool,root,f"selected-{milestone}",continuation,kind,milestone,
                                             deadline,config,level,args.batch)
                            if longer is None or stopped(root,deadline):
                                break
                            longer_dev=panel(pool,root,f"selected-{milestone}-development",
                                             [("extension",longer,config)],dev,"both",deadline)
                            observed=score(longer_dev,"extension",presets={"single","light"})
                            if credible(previous,observed):
                                continuation=longer
                                outcome.update(selected=str(continuation),development=observed)
                                previous=observed
                            else:
                                break
                        if not stopped(root,deadline) and credible(normal,outcome["development"]):
                            final_rows=panel(pool,root,"final-qualification",
                                             [("250k",PARENT,config),("candidate",continuation,config),
                                              ("c2",None,config)],final_scenarios(),"both",deadline)
                            outcome["final_layouts"]=len({r["seed"] for r in final_rows if r["arm"]=="candidate"})
                else:
                    outcome.update(phase="plateau-after-midpoint",selected=str(continuation),development=mid)
        outcome.update(updated=time(),remaining=max(0,deadline-perf_counter()))
        atomic_json(root/"result.json",outcome)
        atomic_json(root/"final-status.json",outcome)
        live=json.loads((root/"status.json").read_text(encoding="utf-8"))
        atomic_json(root/"status.json",{**live,**outcome})
        print(json.dumps(outcome),flush=True)


if __name__=="__main__":
    main()
