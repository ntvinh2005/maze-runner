"""Matched strategic PPO pilots, held-out diagnosis, and simulator replay generation."""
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
from .v5 import summarize
from .v521 import TEAM
from .v52_agents import load52
from .v52_match import PRESETS, play, setup, verify52
from .v53 import init_worker, sha, snapshot
from .v54_learning import optimize
from .v54_strategy import MODES, Policy54, Session54

ROOT = Path("artifacts/v54")
TRAINING = Path("artifacts/v54-training")
VALIDATION = 5_841_000
FINAL = 5_851_000
LABELS = {
    "a0":"A0 · V5.2.1 Frozen champion",
    "a1":"A1 · Controlled feed-forward PPO pilot",
    "a2":"A2 · Goal commitment PPO pilot",
    "a3":"A3 · Recurrent goal commitment PPO pilot",
}
MODELS = {}


def load_actor(mode, path=None, *, initial=TEAM):
    if mode == "a0":
        return load52(path or initial)
    model = Policy54(mode == "a3")
    if path is None:
        source = load52(initial).state_dict()
        missing, unexpected = model.load_state_dict(source,strict=False)
        if unexpected or set(missing) != set(model.state_dict())-set(source):
            raise ValueError("Unexpected historical actor weights")
    else:
        checkpoint = torch.load(path,map_location="cpu",weights_only=True)
        if checkpoint["version"] != 54 or checkpoint["variant"] != mode:
            raise ValueError("Strategic checkpoint and architecture do not match")
        model.load_state_dict(checkpoint["model"])
    return model.eval()


def model_for(mode, weights):
    if weights is None:
        return None
    if mode not in MODELS:
        MODELS[mode] = Policy54(mode=="a3").eval()
    model = MODELS[mode]
    model.load_state_dict({name:torch.from_numpy(value) for name,value in weights.items()})
    return model


def run(rules, seed, mode, model, *, admin="static", warden="scripted", warden_model=None,
        warden_label=None, admin_decider=None, admin_label=None, record=False, learning=False,
        reference=False, sampled=False, deadline=None, teacher_label=None):
    session = Session54(rules,seed,mode,learning=learning,frames=record,mimic=warden=="mimic")
    events = []
    row,replay,examples = play(rules,seed,"learned" if model is not None else "teacher",
                    admin,warden,model=model,warden_model=warden_model,warden_label=warden_label,
                    admin_decider=admin_decider,admin_label=admin_label,
                    record=record,session=session,collect=learning or reference or sampled,
                    sample=learning or sampled,transition_events=events,deadline=deadline,
                    control_label=teacher_label or LABELS[mode],frugal_teacher=True)
    audit = session.audit()
    extra = dict(custody_expired=0,night_damage=0,food_assistance=0,exits_after_gate=0)
    for tick,group in enumerate(events):
        for e in group:
            kind = e["kind"]
            extra["custody_expired"] += kind=="key_drop" and e.get("cause",e.get("reason"))=="custody expired"
            extra["night_damage"] += kind=="hit" and tick%rules.ticks>=rules.daylight
            extra["food_assistance"] += kind=="give_food"
            extra["exits_after_gate"] += kind=="escape" and tick%rules.ticks>=rules.daylight
    if rules.mode=="hidden":
        all_events=[e for group in events for e in group]
        extra["witness_exposure"]=sum(e["kind"]=="exposure" and "cause" in e for e in all_events)
        extra["vote_exposure"]=sum(e["kind"]=="exposure" and "cause" not in e for e in all_events)
        extra["handoffs"]=sum(e["kind"]=="key_transfer" for e in all_events)
    if replay is not None:
        for frame,details in zip(replay["frames"],session.frames):
            frame["strategy54"] = details
        replay["strategic_experiment"] = dict(variant=mode,audit=audit)
    row = dict(row,**extra,audit=audit)
    training = (row,events,np.asarray(session.central),session.samples,rules.population) if learning else None
    return row,replay,training


def rollout(job):
    rules,seed,mode,weights,admin,learning,compare,deadline=job
    model=model_for(mode,weights)
    row,_,data=run(rules,seed,mode,model,admin=admin,learning=learning,
                   reference=compare=="teacher",sampled=compare=="sampled",deadline=deadline,
                   teacher_label="Information-matched teacher" if weights is None else None)
    return row,data


def evaluate(pool, model, mode, rules, seeds, *, admin="static", compare=None, deadline=None):
    weights = snapshot(model) if model is not None else None
    jobs = [(rules,s,mode,weights,admin,False,compare,deadline) for s in seeds]
    return [row for row,_ in pool.map(rollout,jobs) if not row.get("truncated")]


def metrics(rows):
    overall = summarize([{k:v for k,v in row.items() if k!="audit"} for row in rows])
    merged = {}
    for field in ("tick_stats","goal_mix","reference_mix","tools_mix"):
        merged[field] = dict(sum((Counter(row["audit"][field]) for row in rows),Counter()))
    tick = merged["tick_stats"]
    count = tick["active"]
    detail = {k:round(100*tick.get(k,0)/count,3) for k in
              ("switches","valid_abandoned","glade_abandoned","delivery_interrupted","short_rest_wake",
               "farm_abundant","completed_glade","decisions","walk","exploration_ticks")}
    extras = {k:float(np.mean([r[k] for r in rows])) for k in
              ("custody_expired","night_damage","food_assistance","exits_after_gate")}
    return dict(overall,strategic_per_100=detail,**extras,**merged)


def field_rules(preset, size=17):
    return setup(size,preset,economy="balanced")


def validate(pool, actor, variant, count, deadline):
    rows = evaluate(pool,actor,variant,field_rules("strong-night"),
                    range(VALIDATION,VALIDATION+count),deadline=deadline)
    if len(rows)!=count:
        return None
    summary = metrics(rows)
    return dict(merit=[summary["wins"],summary["survived"],summary["escaped"],summary["key_delivery"]],
                summary=summary, seeds=[r["seed"] for r in rows])


def train(args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    anchor = load52(args.initial)
    actor = load_actor(args.variant,initial=args.initial)
    critic = nn.Sequential(nn.Linear(14,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
    optimizer = torch.optim.Adam([{"params":actor.parameters(),"lr":args.lr},
                                  {"params":critic.parameters(),"lr":4e-4}])
    spec = dict(seed=args.seed,initial=sha(args.initial),variant=args.variant,lr=args.lr,
                rollouts=args.rollouts,validation=args.validation)
    history = []
    ticks = episodes = updates = transitions = 0
    seconds = 0.
    best = []
    args.out.mkdir(parents=True,exist_ok=True)
    if args.resume:
        prior = torch.load(args.resume,map_location="cpu",weights_only=True)
        if prior["spec"]!=spec:
            raise ValueError("Resume requires matching training seed, architecture, validation, and rollout size")
        actor.load_state_dict(prior["model"])
        critic.load_state_dict(prior["critic"])
        optimizer.load_state_dict(prior["optimizer"])
        torch.set_rng_state(prior["torch_rng"])
        rng.bit_generator.state = prior["rng"]
        history,best = prior["history"],prior["merit"]
        ticks,episodes,updates,transitions,seconds = prior["progress"]
    started = perf_counter()
    deadline = started+args.seconds

    def persist(row, selected):
        weights = dict(version=54,variant=args.variant,model=actor.state_dict(),selection=row,spec=spec)
        state = dict(weights,optimizer=optimizer.state_dict(),critic=critic.state_dict(),torch_rng=torch.get_rng_state(),
                     rng=rng.bit_generator.state,history=history,merit=best,
                     progress=[ticks,episodes,updates,transitions,seconds+perf_counter()-started])
        atomic_save(args.out/"last.pt",state)
        if selected:
            atomic_save(args.out/"best.pt",weights)
        save(args.out/"curves.json",dict(history=history,spec=spec,seconds=state["progress"][-1]))

    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        if not history:
            val = validate(pool,actor,args.variant,args.validation,deadline)
            if val is None:
                raise ValueError("Time limit reached during initial validation")
            best = val["merit"]
            row = dict(round=0,ticks=0,episodes=0,updates=0,validation=val)
            history.append(row)
            persist(row,True)
            print(args.variant,"initial",val["merit"],flush=True)
        stages = [field_rules(name) for name in ("farming","light","standard","strong-night")]
        while ticks+min(s.horizon for s in stages)<=args.ticks and perf_counter()<deadline:
            weights = snapshot(actor)
            jobs = []
            reserved = 0
            for i in range(args.rollouts):
                e = episodes+i
                rules = stages[(3,1,3,2,3,0,3,2)[e%8]]
                if ticks+reserved+rules.horizon>args.ticks:
                    break
                jobs.append((rules,7_000_000+args.seed*100_000+e,args.variant,weights,"static",True,None,deadline))
                reserved += rules.horizon
            if not jobs:
                break
            data = []
            rows = []
            episodes += len(jobs)
            for row,samples in pool.map(rollout,jobs):
                ticks += row["ticks"]
                transitions += row["transitions"]
                if not row.get("truncated"):
                    rows.append(row)
                    data.append(samples)
            if not data:
                break
            training = optimize(actor,critic,anchor,optimizer,data,rng)
            updates += training["updates"]
            k = len(history)
            row = dict(round=k,ticks=ticks,episodes=episodes,updates=updates,transitions=transitions,
                       train=metrics(rows),optimizer=training,seconds=seconds+perf_counter()-started)
            if k%4==0 or ticks+2*stages[3].horizon>args.ticks:
                row["validation"] = validate(pool,actor,args.variant,args.validation,deadline)
            val = row.get("validation")
            improved = bool(val and val["merit"]>best)
            if improved:
                best = val["merit"]
            history.append(row)
            persist(row,improved)
            print(args.variant,k,ticks,updates,val["merit"] if val else None,flush=True)


def models(paths):
    for mode in MODES:
        source = paths.get(mode)
        if source and Path(source).is_file():
            yield mode,load_actor(mode,source),str(source)
        elif mode=="a0":
            yield mode,load_actor(mode),str(TEAM)


def compare(args):
    started = perf_counter()
    output = {}
    paths = {k:getattr(args,k) for k in MODES}
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for mode,actor,path in models(paths):
            for size in args.sizes:
                for preset in args.presets:
                    rules = field_rules(preset,size)
                    rows = evaluate(pool,actor,mode,rules,range(args.seed,args.seed+args.count),
                                    compare=args.policy)
                    key = f"{mode}/{size}/{preset}"
                    output[key] = dict(metrics=metrics(rows),rows=rows,model=path)
                    print(key,output[key]["metrics"]["wins"],flush=True)
        if args.teacher:
            for size in args.sizes:
                for preset in args.presets:
                    rows = evaluate(pool,None,"a0",field_rules(preset,size),range(args.seed,args.seed+args.count))
                    output[f"teacher/{size}/{preset}"] = dict(metrics=metrics(rows),rows=rows)
                    print("teacher",size,preset,output[f"teacher/{size}/{preset}"]["metrics"]["wins"],flush=True)
    save(args.out,dict(seconds=perf_counter()-started,policy=args.policy,groups=output))


def replay(args):
    model = load_actor(args.variant,args.checkpoint)
    rules = setup(args.size,args.preset,args.mode,economy="balanced",access_keys=2 if args.mode=="hidden" else 1)
    row,recording,_ = run(rules,args.seed,args.variant,model,admin=args.admin,warden=args.warden,record=True)
    save(args.out,recording)
    import json
    verify52(json.loads(args.out.read_text(encoding="utf-8")))
    print(args.out,row["success"],row["survived"],row["escaped"],row["ticks"])


def main():
    init_worker()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("variant",choices=MODES[1:])
    trainer.add_argument("--initial",type=Path,default=TEAM)
    trainer.add_argument("--resume",type=Path)
    trainer.add_argument("--seed",type=int,default=19)
    trainer.add_argument("--ticks",type=int,default=25400)
    trainer.add_argument("--seconds",type=int,default=900)
    trainer.add_argument("--rollouts",type=int,default=10)
    trainer.add_argument("--validation",type=int,default=16)
    trainer.add_argument("--lr",type=float,default=4e-5)
    trainer.set_defaults(func=train)
    evaluation = commands.add_parser("compare")
    for k in MODES:
        evaluation.add_argument("--"+k,type=Path)
    evaluation.add_argument("--seed",type=int,default=FINAL)
    evaluation.add_argument("--count",type=int,default=64)
    evaluation.add_argument("--sizes",type=int,nargs="+",default=[17])
    evaluation.add_argument("--presets",choices=PRESETS,nargs="+",default=["strong-night"])
    evaluation.add_argument("--policy",choices=("teacher","sampled"))
    evaluation.add_argument("--teacher",action="store_true")
    evaluation.set_defaults(func=compare)
    recording = commands.add_parser("replay")
    recording.add_argument("variant",choices=MODES)
    recording.add_argument("--checkpoint",type=Path)
    recording.add_argument("--seed",type=int,required=True)
    recording.add_argument("--size",type=int,default=17)
    recording.add_argument("--mode",choices=("specialized","classic","hidden"),default="specialized")
    recording.add_argument("--admin",default="static")
    recording.add_argument("--warden",default="scripted")
    recording.add_argument("--preset",choices=PRESETS,default="strong-night")
    recording.set_defaults(func=replay)
    for item in (trainer,evaluation):
        item.add_argument("--workers",type=int,default=4)
    for item in (trainer,evaluation,recording):
        item.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.func(args)


if __name__=="__main__":
    main()
