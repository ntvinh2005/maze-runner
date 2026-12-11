"""Bounded on-policy multi-agent PPO for V5.9 expedition decisions."""
import argparse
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
from .v59 import CHECKPOINT, Session59
from .v59_actor import Actor59, Critic59, MODEL_SCHEMA
from .v59_world import loyal_reward, setup59

SIZE_MIX=(17,25,25,31,31,31,31,41,41,41)
SPLITS={"train":6_100_000,"dev":6_300_000,"test":6_500_000}
REFERENCE=None


def seed_job(seed,index,split):
    # Independent keyed RNG for the map mix and difficulty.
    rg=np.random.default_rng([seed,index,191])
    size=SIZE_MIX[int(rg.integers(len(SIZE_MIX)))]
    preset=("navigation","navigation","farming","light")[int(rg.integers(4))]
    return SPLITS[split]+seed*1000+index,size,preset


def rollout(job):
    global REFERENCE
    (seed,size,preset),weights,opts,deadline=job
    if REFERENCE is None:
        REFERENCE=actor_for()
    model=Actor59()
    model.load_state_dict(weights)
    model.eval()
    rules=setup59(preset,size,economy=opts["economy"],time_penalty=opts["time"],
                  death_penalty=opts["death"],unlock_reward=opts["unlock"])
    session=Session59(rules,seed,"expedition-learned",model=model,training=True,interval=opts["interval"],
                      history=opts["history"])
    w=session.world
    states=[]
    rewards=[]
    samples=[]
    limit=opts["limit"]
    clock=perf_counter()
    while not w.done and (not limit or w.tick<limit) and (deadline is None or perf_counter()<deadline):
        states.append(critic_input(w))
        actions,_=session.actions(REFERENCE,None,"learned","scripted",None,"none")
        for i,m in enumerate(session.minds):
            trace=m.trace59 if w.active(i) else None
            if trace is not None:
                override=m.detail.get("interaction_overridden",False)
                samples.append((w.tick,i,trace,override,m.detail["kind"]))
        w.step5(actions)
        reward,_=loyal_reward(w,session.before)
        rewards.append(reward)
    states.append(critic_input(w))
    return dict(states=np.asarray(states,np.float32),rewards=np.asarray(rewards,np.float32),
                samples=samples,terminated=w.done,ticks=w.tick,decisions=session.transitions,
                seed=seed,size=size,preset=preset,full=all(w.escaped),escaped=sum(w.escaped),
                deaths=sum(h<=0 for h in w.health),opened=w.opened,seconds=perf_counter()-clock)


def returns(rewards,values,terminated,gamma,lam):
    values=np.asarray(values,dtype=np.float64).copy()
    if terminated:
        values[-1]=0.
    advantages=np.zeros(len(rewards),np.float64)
    tail=0.
    for t in range(len(rewards)-1,-1,-1):
        delta=rewards[t]+gamma*values[t+1]-values[t]
        tail=delta+gamma*lam*tail
        advantages[t]=tail
    return values,np.append(values[:-1]+advantages,values[-1])


def duration_advantage(rewards,values,targets,start,end,gamma):
    return (sum(gamma**i*r for i,r in enumerate(rewards[start:end]))+
            gamma**(end-start)*targets[end]-values[start])


def samples_of(rollout,critic,gamma,lam):
    with torch.no_grad():
        values=critic(torch.from_numpy(rollout["states"])).flatten().numpy()
    rewards=rollout["rewards"]
    values,targets=returns(rewards,values,rollout["terminated"],gamma,lam)
    ends={}
    rows=[]
    for start,i,trace,_,_ in reversed(rollout["samples"]):
        end=ends.get(i,len(rewards))
        ends[i]=start
        # Only the sampled intent has a policy probability. C2 overrides are
        # recorded as transitions of its executor, never extra sampled actions.
        rows.append((*trace,duration_advantage(rewards,values,targets,start,end,gamma)))
    return rows,torch.as_tensor(targets[:-1],dtype=torch.float32)


def batch(rows):
    count=len(rows)
    width=max(len(row[0]) for row in rows)
    features=np.zeros((count,width,rows[0][0].shape[-1]),np.float32)
    peers=np.zeros((count,width,rows[0][1].shape[-1]),np.float32)
    pool=np.stack([row[2] for row in rows])
    mask=np.zeros((count,width),bool)
    for i,(f,p,_,_,_,_) in enumerate(rows):
        features[i,:len(f)],peers[i,:len(p)],mask[i,:len(f)]=f,p,True
    return [torch.from_numpy(x) for x in (features,peers,pool,mask)]


def optimize(actor,critic,optimizer,episodes,generator,gamma,lam,epochs):
    trajectories=[samples_of(ep,critic,gamma,lam) for ep in episodes]
    rows=[row for samples,_ in trajectories for row in samples]
    if not rows:
        return 0,{}
    states=torch.from_numpy(np.concatenate([ep["states"][:-1] for ep in episodes]))
    targets=torch.cat([t for _,t in trajectories])
    a=np.asarray([row[-1] for row in rows],np.float32)
    a=(a-a.mean())/(a.std()+1e-6)
    logs=[]
    for _ in range(epochs):
        indices=generator.permutation(len(rows))
        for start in range(0,len(rows),256):
            take=indices[start:start+256]
            picked=[rows[int(i)] for i in take]
            f,p,team,mask=batch(picked)
            distribution=torch.distributions.Categorical(logits=actor(f,p,team).masked_fill(~mask,-torch.inf))
            selected=torch.tensor([r[3] for r in picked])
            old=torch.tensor([r[4] for r in picked])
            ratio=(distribution.log_prob(selected)-old).exp()
            advantage=torch.from_numpy(a[take])
            policy=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
            value_idx=generator.integers(0,len(states),len(take))
            value=torch.nn.functional.smooth_l1_loss(critic(states[value_idx]).flatten(),targets[value_idx])
            entropy=distribution.entropy().mean()
            loss=policy+.5*value-.008*entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*actor.parameters(),*critic.parameters()],.5)
            optimizer.step()
            logs.append([float(policy.detach()),float(value.detach()),float(entropy.detach())])
    return len(logs),dict(zip(("policy_loss","value_loss","entropy"),
                               map(float,np.asarray(logs).mean(0))))


def train(args):
    init_worker()
    torch.manual_seed(args.seed)
    generator=np.random.default_rng(args.seed)
    model,critic=Actor59(),Critic59()
    optimizer=torch.optim.Adam([*model.parameters(),*critic.parameters()],lr=.00025)
    opts={k:getattr(args,k) for k in ("economy","death","unlock","time","interval","history","limit")}
    signature=dict(seed=args.seed,gamma=args.gamma,lam=args.lam,epochs=args.epochs,
                   batch=args.batch,options=opts)
    manifest=[]
    episodes=ticks=updates=0
    elapsed=0.
    if args.resume:
        saved=torch.load(args.out,map_location="cpu",weights_only=True)
        if saved["signature"]!=signature:
            raise ValueError("Resume settings do not match the checkpoint")
        model.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.bit_generator.state=json.loads(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        episodes,ticks,updates,elapsed=(saved[k] for k in ("episodes","ticks","updates","seconds"))
        manifest=saved["manifest"]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if not args.resume:
        torch.save(dict(schema=MODEL_SCHEMA,actor=model.state_dict()),args.out.with_suffix(".initial.pt"))
    started=perf_counter()
    pool=ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) if args.workers>1 else None
    try:
        while ticks<args.ticks and perf_counter()-started<args.seconds:
            weights={k:v.detach().cpu() for k,v in model.state_dict().items()}
            deadline=None if args.finish_batch else started+args.seconds
            jobs=[(seed_job(args.seed,episodes+i,"train"),weights,opts,deadline) for i in range(args.batch)]
            results=list(pool.map(rollout,jobs) if pool else map(rollout,jobs))
            completed=[episode for episode in results if episode["ticks"]]
            count,losses=optimize(model,critic,optimizer,completed,generator,args.gamma,args.lam,args.epochs)
            episodes+=len(results)
            ticks+=sum(r["ticks"] for r in results)
            updates+=count
            rows=[{k:v for k,v in r.items() if k not in ("states","rewards","samples")} |
                  dict(reward=float(r["rewards"].sum()),sampled=len(r["samples"]),
                       overrides=sum(row[3] for row in r["samples"])) for r in results]
            current=elapsed+perf_counter()-started
            manifest.append(dict(ticks=ticks,updates=updates,episodes=episodes,seconds=current,games=rows,**losses))
            body=dict(schema=MODEL_SCHEMA,actor=model.state_dict(),critic=critic.state_dict(),
                      optimizer=optimizer.state_dict(),numpy_rng=json.dumps(generator.bit_generator.state),
                      torch_rng=torch.get_rng_state(),signature=signature,episodes=episodes,ticks=ticks,
                      updates=updates,seconds=current,manifest=manifest)
            torch.save(body,args.out.with_suffix(".tmp"))
            args.out.with_suffix(".tmp").replace(args.out)
            args.out.with_suffix(".json").write_text(json.dumps(dict(signature=signature,manifest=manifest,
                hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in
                        (args.out,args.out.with_suffix(".initial.pt")) if p.exists()}),indent=2),encoding="utf-8")
            print(dict(ticks=ticks,episodes=episodes,updates=updates,seconds=round(current,1),
                       escapes=sum(r["escaped"] for r in rows)),flush=True)
    finally:
        if pool:
            pool.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=CHECKPOINT)
    p.add_argument("--ticks",type=int,default=50000)
    p.add_argument("--seconds",type=float,default=14400)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--seed",type=int,default=59)
    p.add_argument("--gamma",type=float,default=.999)
    p.add_argument("--lam",type=float,default=.985)
    p.add_argument("--interval",type=int,default=6)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--history",choices=("full","capability","none","shuffle"),default="full")
    p.add_argument("--economy",choices=("balanced","activity-based","legacy"),default="activity-based")
    p.add_argument("--death",type=float,default=-2.)
    p.add_argument("--unlock",type=float,default=.5)
    p.add_argument("--time",type=float,default=.4)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--finish-batch",action="store_true",help="Let already scheduled episodes finish at the wall-clock limit")
    args=p.parse_args()
    if min(args.workers,args.batch,args.epochs,args.interval,args.ticks)<1:
        p.error("Training dimensions must be positive")
    train(args)


if __name__=="__main__":
    main()
