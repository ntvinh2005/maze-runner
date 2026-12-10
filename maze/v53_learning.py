"""Feed-forward PPO for V5.2 goal, speech and interaction decisions."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .v52 import batch


def stats(model,entries):
    (goals,state,extra,options,gm,om),split,speech=batch(entries)
    goals,value=model.goals(goals,state,extra,gm)
    options=model.options(options,state,extra,om)
    speech_logits=options.masked_fill(~speech,-torch.inf)
    tools=options.masked_fill(speech,-torch.inf)
    goal_dist=torch.distributions.Categorical(logits=goals)
    speech_dist=torch.distributions.Categorical(logits=speech_logits)
    tool_dist=torch.distributions.Categorical(logits=tools)
    labels=lambda i:torch.tensor([e[i] for e in entries])
    executed=labels(11).bool()
    logp=goal_dist.log_prob(labels(8))+speech_dist.log_prob(labels(9))
    logp=logp+torch.where(executed,tool_dist.log_prob(split+labels(10)),0.)
    entropy=goal_dist.entropy()+speech_dist.entropy()+torch.where(executed,tool_dist.entropy(),0.)
    return logp,value,entropy,(goals,speech_logits,tools,split)


def discounted(rewards,gamma=.997):
    values=np.empty(len(rewards),dtype=np.float32)
    future=0.
    for tick in range(len(rewards)-1,-1,-1):
        future=float(rewards[tick])+gamma*future
        values[tick]=future
    return values


def faction_rewards(row,events,population,faction):
    """Reward recorded progress once, with shared credit even after one actor exits."""
    reward=np.full(row["ticks"],-.0007,np.float32)
    if len(events)!=row["ticks"]:
        raise ValueError("Rewards need one event batch per executed simulator tick")
    if faction=="warden":
        component={"eliminated":-.5,"escape":-.14,"exposure":-.2}
        outcome=row["saboteur_win"]
    else:
        component={"exit_unlocked":.18,"escape":.60/population,"eliminated":-.60/population}
        outcome=row["success"]
    for index,step in enumerate(events):
        reward[index]+=sum(component.get(e["kind"],0.) for e in step)
    reward[-1]+=float(outcome)
    return reward


def optimize_ppo(model,optimizer,items,rng,*,epochs=2,minibatch=160,clip=.15,bc=.08):
    entries,old_logs,old_values,returns=zip(*items)
    old=np.asarray(old_logs,dtype=np.float32)
    targets=np.asarray(returns,dtype=np.float32)
    values=np.asarray(old_values,dtype=np.float32)
    advantages=targets-values
    advantages=(advantages-advantages.mean())/max(1e-5,advantages.std())
    logs=[]
    for _ in range(epochs):
        indices=rng.permutation(len(items))
        for start in range(0,len(items),minibatch):
            idx=indices[start:start+minibatch]
            selected=[entries[i] for i in idx]
            logp,value,entropy,heads=stats(model,selected)
            change=logp-torch.from_numpy(old[idx])
            ratio=change.exp()
            adv=torch.from_numpy(advantages[idx])
            approx_kl=float(((ratio-1)-change).detach().mean())
            if approx_kl>.035 and logs:
                return reduce_logs(logs,True)
            surrogate=torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv)
            fit=F.smooth_l1_loss(value,torch.from_numpy(targets[idx]))
            actor=-surrogate.mean()
            regularize=torch.zeros(())
            if bc:
                goal,speech,tool,split=heads
                teacher=lambda k:torch.tensor([e[k] for e in selected])
                regularize=F.cross_entropy(goal,teacher(5))+.35*F.cross_entropy(speech,teacher(6))
                regularize=regularize+.5*F.cross_entropy(tool,split+teacher(7))
            loss=actor+.35*fit-.002*entropy.mean()+bc*regularize
            if not torch.isfinite(loss):
                raise ValueError("PPO produced a nonfinite loss")
            optimizer.zero_grad()
            loss.backward()
            norm=nn.utils.clip_grad_norm_(model.parameters(),.65,error_if_nonfinite=True)
            optimizer.step()
            logs.append((float(actor.detach()),float(fit.detach()),float(entropy.detach().mean()),approx_kl,
                         float(((ratio.detach()-1.).abs()>clip).float().mean()),float(norm)))
    return reduce_logs(logs,False)


def reduce_logs(logs,stopped):
    metrics=dict(zip(("actor","value","entropy","kl","clip_fraction","gradient_norm"),
                     np.mean(logs,axis=0).tolist()))
    return dict(metrics,updates=len(logs),kl_stopped=stopped)
