"""Headless local PPO for factorized decisions with authentic curriculum resets."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .v53 import init_worker
from .v54_strategy import critic_input
from .v55 import actor_for
from .v59_actor import Critic59
from .v59_train import returns
from .v59_world import loyal_reward
from .v591 import CHECKPOINT, Session591
from .v591_actor import FactorPolicy, HEADS, SCHEMA
from .v591_world import setup591

CURRICULA={
    "a":((17,"navigation"),(17,"farming"),(25,"navigation"),(25,"farming")),
    "b":((25,"farming"),(31,"farming"),(25,"light"),(31,"light")),
    "c":((31,"farming"),(41,"farming"),(31,"light"),(41,"light")),
    "d":((31,"strong-night"),(41,"light"),(31,"strong-night"),(41,"strong-night")),
}
REFERENCE=None


def job_at(seed,index,stage):
    size,preset=CURRICULA[stage][index%len(CURRICULA[stage])]
    return 11_000_000+seed*100_000+index,size,preset


def establish_reset(rules,seed,deadline):
    """Reach a real state under a frozen reference and stop at the first milestone."""
    global REFERENCE
    if REFERENCE is None:
        REFERENCE=actor_for()
    parent=Session591(rules,seed,"born-c2")
    w=parent.world
    for _ in range(min(rules.daylight+40,150)):
        if w.done or deadline is not None and perf_counter()>=deadline:
            break
        actions,_=parent.actions(REFERENCE,None,"learned","scripted",None,"none")
        w.step5(actions)
        if w.opened or any(w.has_key(i) for i in w.loyal):
            if not w.done:
                return parent,w.tick
            break
    return None,w.tick


def rollout(job):
    (seed,size,preset),weights,config,deadline,reset=job
    from time import perf_counter_ns
    started=perf_counter()
    profile=Counter()
    actor=FactorPolicy()
    actor.load_state_dict(weights)
    actor.eval()
    rules=setup591(preset,size)
    controller=None
    opponent="static"
    if config["stage"]=="d":
        from .v57_admin import controller_for
        opponent="geometry57" if seed%2 else "timed57"
        controller=controller_for(opponent)
    session=Session591(rules,seed,"born-learned",model=actor,training=True,
                       interval=config["interval"],temperature=config["temperature"])
    prefix=0
    if reset:
        parent,prefix=establish_reset(rules,seed,deadline)
        if parent is not None:
            session.world=parent.world
            session.rng=parent.rng
            for old,new in zip(parent.minds,session.minds):
                new.__dict__.update(old.__dict__)
    w=session.world
    start=w.tick
    reset_kind=("open" if w.opened else "carrier") if start else None
    states=[]
    rewards=[]
    samples=[]
    limit=config["limit"]
    while not w.done and (not limit or w.tick-start<limit) and (
            deadline is None or perf_counter()<deadline):
        stamp=perf_counter_ns()
        if controller is not None:
            w.advance_admin()
            if w.opportunity:
                choices=w.options()
                w.edit(choices[controller(w,choices,session.admin_rng)],choices)
        states.append(critic_input(w))
        actions,_=session.actions(actor,None,"learned","scripted",None,"none")
        now=perf_counter_ns()
        profile["actor_and_routes"]+=now-stamp
        for i,m in enumerate(session.minds):
            if w.active(i) and m.trace591:
                samples.append((w.tick-start,m.trace591))
        w.step5(actions)
        reward,_=loyal_reward(w,session.before)
        rewards.append(reward)
        profile["world_step"]+=perf_counter_ns()-now
    states.append(critic_input(w))
    sums=Counter()
    for mind in session.minds:
        sums.update(mind.option_counts)
    return dict(states=np.asarray(states,np.float32),rewards=np.asarray(rewards,np.float32),
                samples=samples,terminated=w.done,ticks=w.tick-start,decisions=session.transitions,
                seed=seed,size=size,preset=preset,full=all(w.escaped),escaped=sum(w.escaped),
                deaths=sum(h<=0 for h in w.health),opened=w.opened,seconds=perf_counter()-started,
                reset=reset_kind,prefix_ticks=prefix,origin=start,opponent=opponent,counts=dict(sums),
                profile={k:v/1e9 for k,v in profile.items()})


def stack(records):
    size=max(len(h.rows) for h in records)
    features=np.zeros((len(records),size,records[0].rows.shape[-1]),np.float32)
    people=np.zeros((len(records),size,records[0].partners.shape[-1]),np.float32)
    mask=np.zeros((len(records),size),bool)
    for i,h in enumerate(records):
        width=len(h.rows)
        features[i,:width]=h.rows
        people[i,:width]=h.partners
        mask[i,:width]=True
    return tuple(map(torch.from_numpy,(features,np.stack([x.context for x in records]),
                     people,np.stack([x.team for x in records]),mask)))


def trajectory(ep,critic,gamma,lam):
    with torch.no_grad():
        value=critic(torch.from_numpy(ep["states"])).flatten().numpy()
    values,targets=returns(ep["rewards"],value,ep["terminated"],gamma,lam)
    rows=[(heads,targets[t]-values[t]) for t,heads in ep["samples"]]
    return rows,targets[:-1]


def optimize(actor,critic,optimizer,episodes,rng,cfg):
    outcomes=[trajectory(ep,critic,cfg["gamma"],cfg["gae"]) for ep in episodes if ep["ticks"]]
    rows=[row for trace,_ in outcomes for row in trace]
    if not rows:
        return 0,{}
    states=torch.from_numpy(np.concatenate([ep["states"][:-1] for ep in episodes if ep["ticks"]]))
    targets=torch.as_tensor(np.concatenate([v for _,v in outcomes]),dtype=torch.float32)
    adv=np.asarray([a for _,a in rows],np.float32)
    adv=(adv-adv.mean())/(adv.std()+1e-6)
    updates=0
    results=[]
    for _ in range(cfg["epochs"]):
        indices=rng.permutation(len(rows))
        for i in range(0,len(indices),cfg["minibatch"]):
            idx=indices[i:i+cfg["minibatch"]]
            trace=[rows[k][0] for k in idx]
            old=torch.tensor([sum(h.logp for h in row) for row in trace],dtype=torch.float32)
            logp=torch.zeros(len(idx))
            entropy=torch.zeros(len(idx))
            for kind in HEADS:
                selected=[(j,h) for j,row in enumerate(trace) for h in row if h.kind==kind]
                if not selected:
                    continue
                offsets,records=zip(*selected)
                features,context,peers,team,mask=stack(records)
                pred=actor.score(kind,features,context,peers,team,mask)/cfg["temperature"]
                dist=torch.distributions.Categorical(logits=pred)
                chosen=torch.tensor([h.chosen for h in records])
                scatter=torch.tensor(offsets)
                logp=logp.index_add(0,scatter,dist.log_prob(chosen))
                entropy=entropy.index_add(0,scatter,dist.entropy())
            ratio=(logp-old).exp()
            a=torch.from_numpy(adv[idx])
            policy=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()
            sampled=rng.integers(0,len(states),len(idx))
            value=torch.nn.functional.smooth_l1_loss(critic(states[sampled]).flatten(),targets[sampled])
            loss=policy+.5*value-.003*entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*actor.parameters(),*critic.parameters()],.5)
            optimizer.step()
            updates+=1
            results.append([float(policy.detach()),float(value.detach()),float(entropy.detach().mean())])
    return updates,dict(zip(("policy","value","entropy"),map(float,np.mean(results,axis=0))))


def train(args):
    init_worker()
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    actor=FactorPolicy(actor_for())
    critic=Critic59()
    optimizer=torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=args.lr)
    config={k:getattr(args,k) for k in ("temperature","interval","seed","stage","reset_every","lr",
                                       "gamma","gae","limit","epochs","minibatch","batch")}
    manifest=[]
    ticks=jobs=updates=0
    elapsed=0.
    if args.resume:
        check=torch.load(args.out,weights_only=True,map_location="cpu")
        previous_config=check["config"]
        stages=tuple(CURRICULA)
        allowed_advance=(args.advance_stage and stages.index(args.stage)==stages.index(previous_config["stage"])+1
                         and {**previous_config,"stage":args.stage}==config)
        if previous_config!=config and not allowed_advance:
            raise ValueError("Resume requires saved settings or an explicit one-stage curriculum advance")
        actor.load_state_dict(check["actor"])
        critic.load_state_dict(check["critic"])
        optimizer.load_state_dict(check["optimizer"])
        rng.bit_generator.state=json.loads(check["numpy_rng"])
        torch.set_rng_state(check["torch_rng"])
        ticks,jobs,updates,elapsed,manifest=(check[k] for k in ("ticks","jobs","updates","seconds","manifest"))
    else:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(schema=SCHEMA,actor=actor.state_dict(),config=config),args.out.with_suffix(".initial.pt"))
    pool=ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) if args.workers>1 else None
    now=perf_counter()
    deadline=now+args.seconds
    # Workers finish at a simulator tick and GAE bootstraps truncated segments.
    try:
        while ticks<args.ticks and perf_counter()<deadline:
            # A single deterministic model snapshot is shared for each on-policy batch.
            weights={k:v.detach().cpu() for k,v in actor.state_dict().items()}
            done=list((pool.map if pool else map)(rollout,[
                (job_at(args.seed,jobs+j,args.stage),weights,config,deadline,
                 bool(args.reset_every and (jobs+j+1)%args.reset_every==0))
                for j in range(args.batch)]))
            next_ticks=ticks+sum(x["ticks"] for x in done)
            if next_ticks==ticks:
                break
            operations,loss=optimize(actor,critic,optimizer,done,rng,config)
            previous=ticks
            ticks=next_ticks
            updates+=operations
            jobs+=len(done)
            rows=[{k:v for k,v in e.items() if k not in ("states","rewards","samples")}|
                  dict(reward=float(e["rewards"].sum()),agent_samples=len(e["samples"])) for e in done]
            seconds=elapsed+perf_counter()-now
            manifest.append(dict(ticks=ticks,jobs=jobs,updates=updates,seconds=seconds,runs=rows,**loss))
            state=dict(schema=SCHEMA,config=config,actor=actor.state_dict(),critic=critic.state_dict(),
                       optimizer=optimizer.state_dict(),ticks=ticks,jobs=jobs,updates=updates,seconds=seconds,
                       manifest=manifest,numpy_rng=json.dumps(rng.bit_generator.state),torch_rng=torch.get_rng_state())
            tmp=args.out.with_suffix(".tmp")
            torch.save(state,tmp)
            tmp.replace(args.out)
            for milestone in (10000,25000,50000,100000,250000,500000,1000000):
                if previous<milestone<=ticks:
                    torch.save(state,args.out.with_suffix(f".{milestone}.pt"))
            args.out.with_suffix(".json").write_text(json.dumps(dict(config=config,manifest=manifest,
                sha256=sha256(args.out.read_bytes()).hexdigest()),indent=2),encoding="utf-8")
            print(dict(ticks=ticks,updates=updates,jobs=jobs,seconds=round(seconds,1),
                       full=sum(e["full"] for e in rows),unlocks=sum(e["opened"] for e in rows)),flush=True)
    finally:
        if pool:
            pool.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=CHECKPOINT)
    p.add_argument("--seed",type=int,default=591)
    p.add_argument("--ticks",type=int,default=50000)
    p.add_argument("--seconds",type=float,default=28800)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--stage",choices=CURRICULA,default="a")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--minibatch",type=int,default=256)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--interval",type=int,default=4)
    p.add_argument("--temperature",type=float,default=.55)
    p.add_argument("--reset-every",type=int,default=5)
    p.add_argument("--gamma",type=float,default=.999)
    p.add_argument("--gae",type=float,default=.99)
    p.add_argument("--lr",type=float,default=.00015)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--advance-stage",action="store_true",help="Continue an existing optimizer into the next curriculum stage")
    cfg=p.parse_args()
    if min(cfg.temperature,cfg.batch,cfg.workers,cfg.minibatch,cfg.interval,cfg.epochs,cfg.seconds)<=0:
        p.error("Training dimensions must be positive")
    train(cfg)


if __name__=="__main__":
    main()
