"""Bounded cognitive trials, option returns, replay artifacts and resume."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.distributions import Categorical

from . import cognition as cog
from .evaluate import episode, verify_replay, summarize, write_json, EVAL_START
from .train import source_digest, hardware
from .policies import Administrator
from .world import Rules


class Team:
    def __init__(self,n,mode,model,rng,*,greedy=False,ablate=False,record=False,interval=10,gamma=.99):
        self.mode,self.model,self.rng = mode,model,rng
        self.greedy,self.ablate,self.record = greedy,ablate,record
        self.interval,self.gamma = interval,gamma
        self.minds = [cog.Mind() for _ in range(n)]
        self.current = [None]*n
        self.decisions,self.rewards,self.snapshots = [],[],[]

    def close(self,i,tick,reason):
        decision = self.current[i]
        if decision:
            decision.update(duration=tick-decision["tick"],reason=reason)
            self.current[i] = None

    def choose(self,observation,tick,edit_window,active,health):
        boards,scalars = observation
        moves = [0]*len(self.minds)
        for i,mind in enumerate(self.minds):
            if not active[i]:
                continue
            if self.ablate:
                mind.cells.clear()
                mind.visits = {mind.position:1}
                mind.threats.clear()
            mind.observe(boards[i],tick,edit_window,edit_window)
            current = self.current[i]
            if current:
                kind,target,_ = current["goal"]
                parents = mind.routes()
                if target not in parents or (kind=="relic" and mind.cells[target].feature!="relic"):
                    self.close(i,tick,"route or target invalidated")
                elif mind.position==target and kind not in ("wait","plate"):
                    self.close(i,tick,"arrived")
                elif tick-current["tick"]>=self.interval:
                    self.close(i,tick,"budget elapsed")
                else:
                    current["route"] = mind.path(target,parents)
            if self.current[i] is None:
                goals = mind.goals(self.mode=="primitive")
                features = mind.features(goals,scalars[i],health[i],tick)
                if self.mode=="heuristic":
                    choice = cog.heuristic(goals)
                    probs = None
                else:
                    logits,_ = self.model(torch.from_numpy(features))
                    probs = torch.softmax(logits,dim=-1).numpy()
                    choice = int(probs.argmax() if self.greedy else self.rng.choice(len(probs),p=probs/probs.sum()))
                choice_record = dict(agent=i,tick=tick,goal=goals[choice],route=goals[choice][2],
                                     candidates=goals,probabilities=None if probs is None else probs.tolist(),
                                     log_probability=None if probs is None else float(np.log(probs[choice])),
                                     index=choice,features=features)
                self.decisions.append(choice_record)
                self.current[i] = choice_record
                mind.events.append((tick,"goal selected",goals[choice][1],goals[choice][0]))
            moves[i] = cog.action(mind.position,self.current[i]["route"])
            if self.record:
                self.snapshots.append(dict(agent=i,tick=tick,route=self.current[i]["route"],
                                           selected=self.current[i]["tick"],**{"memory":mind.snapshot(tick)}))
        return moves

    def advance(self,deltas,reward,active,done):
        self.rewards.append(reward)
        end = len(self.rewards)
        for i,(mind,delta) in enumerate(zip(self.minds,deltas)):
            mind.move(delta)
            if done or not active[i] or self.mode=="primitive":
                self.close(i,end,"episode ended" if done else "inactive" if not active[i] else "primitive step")

    def returns(self):
        future = np.zeros(len(self.rewards)+1,np.float32)
        for t in range(len(self.rewards)-1,-1,-1):
            future[t] = self.rewards[t]+self.gamma*future[t+1]
        for d in self.decisions:
            t,end = d["tick"],d["tick"]+d["duration"]
            interval_reward = sum(self.gamma**(j-t)*self.rewards[j] for j in range(t,end))
            yield d,interval_reward+self.gamma**(end-t)*float(future[end]),interval_reward

    def metrics(self):
        return dict(decisions=len(self.decisions),arrived=sum(d["reason"]=="arrived" for d in self.decisions),
                    replans=sum(d["reason"]=="route or target invalidated" for d in self.decisions),
                    observed_cells=sum(len(m.cells) for m in self.minds),
                    mean_duration=float(np.mean([d["duration"] for d in self.decisions])))

    def recording(self):
        return dict(schema=1,coordinates="spawn-relative",mode=self.mode,interval=self.interval,frames=self.snapshots,
                    goals=[{**{k:v for k,v in d.items() if k!="features"},"discounted_interval_reward":r}
                           for d,_,r in self.returns()])


def trial(rules,seed,mode,model,*,record=False,ablate=False,sampled=False):
    team = Team(rules.runners,mode,model,np.random.default_rng(seed+331),
                greedy=not sampled,record=record,ablate=ablate,gamma=rules.gamma)
    label = {"runner":f"cognitive:{mode}"+(":no-memory" if ablate else ""),"admin":"scripted:static"}
    row,replay = episode(rules,seed,"reference","static",record=record,labels=label,controller=team)
    return row,replay,team


def optimize(model,optimizer,teams,*,dagger=False):
    entries = [entry for team in teams for entry in team.returns()]
    longest = max(len(d["features"]) for d,_,_ in entries)
    features = np.zeros((len(entries),longest,cog.FEATURES),np.float32)
    mask = np.zeros(features.shape[:2],bool)
    actions,targets = [],[]
    for i,(d,g,_) in enumerate(entries):
        size = len(d["features"])
        features[i,:size] = d["features"]
        mask[i,:size] = True
        actions.append(d["index"])
        targets.append(g)
    x,valid = torch.from_numpy(features),torch.from_numpy(mask)
    logits = model.score(x).squeeze(-1).masked_fill(~valid,-torch.inf)
    value = model.value((x*valid[...,None]).sum(1)/valid.sum(1,keepdim=True)).squeeze(-1)
    dist = Categorical(logits=logits)
    target = torch.tensor(targets,dtype=torch.float32)
    advantage = target-value.detach()
    policy = -(dist.log_prob(torch.tensor(actions))*advantage).mean()
    critic = (value-target).square().mean()
    entropy = dist.entropy().mean()
    imitation = None
    if dagger:
        expert = torch.tensor([cog.heuristic(d["candidates"]) for d,_,_ in entries])
        imitation = -dist.log_prob(expert).mean()
    loss = imitation if dagger else policy+.5*critic-.02*entropy
    optimizer.zero_grad()
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
    optimizer.step()
    return dict(policy_loss=policy.item(),value_loss=critic.item(),entropy=entropy.item(),grad_norm=grad.item(),
                imitation_loss=None if imitation is None else imitation.item())


def train(args,rules):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(args.seed)
    model = cog.GoalPolicy()
    optimizer = torch.optim.Adam(model.parameters(),lr=.002)
    count = ticks = active_steps = 0
    if args.resume:
        saved = torch.load(args.resume,weights_only=True)
        if (saved["rules"]!=vars(rules) or saved["mode"]!=args.mode or saved["seed"]!=args.seed
                or saved.get("dagger",False)!=args.dagger):
            raise ValueError("Resume requires the same rules, mode and seed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        count,ticks,active_steps = saved["episodes"],saved["ticks"],saved["agent_transitions"]
    start = time.perf_counter()
    metrics = []
    while count<args.episodes and time.perf_counter()-start<args.seconds:
        batch = [trial(rules,args.seed*10000+k,args.mode,model,sampled=True)
                 for k in range(count,min(count+8,args.episodes))]
        score = optimize(model,optimizer,[team for _,_,team in batch],dagger=args.dagger)
        count += len(batch)
        ticks += sum(row["ticks"] for row,_,_ in batch)
        active_steps += sum(sum(d["duration"] for d in team.decisions) for _,_,team in batch)
        metrics.append(dict(episodes=count,ticks=ticks,**score))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),episodes=count,ticks=ticks,
                    agent_transitions=active_steps,rules=vars(rules),mode=args.mode,seed=args.seed,dagger=args.dagger,
                    source_sha256=source_digest()),args.out)
    report = dict(episodes=count,ticks=ticks,agent_transitions=active_steps,
                  elapsed=time.perf_counter()-start,mode=args.mode,seed=args.seed,updates=metrics,dagger=args.dagger,
                  hardware=hardware("cpu",model,Administrator()),rules=vars(rules),source_sha256=source_digest())
    write_json(args.out.with_suffix(".json"),report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("updates","rules")}))


def evaluate(args,rules):
    model = None
    if args.mode!="heuristic":
        checkpoint = torch.load(args.checkpoint,weights_only=True)
        if checkpoint["mode"]!=args.mode:
            raise ValueError("Mode does not match checkpoint")
        model = cog.GoalPolicy()
        model.load_state_dict(checkpoint["model"])
    rows = []
    for seed in range(EVAL_START[args.split]+args.offset,EVAL_START[args.split]+args.offset+args.episodes):
        row,_,_ = trial(rules,seed,args.mode,model,ablate=args.ablate)
        rows.append(row)
    if args.replay:
        representative = next((r for r in rows if r["success"]),rows[0])
        _,replay,_ = trial(rules,representative["seed"],args.mode,model,record=True,ablate=args.ablate)
        write_json(args.replay,replay)
        verify_replay(json.loads(args.replay.read_text(encoding="utf8")))
    report = dict(summary=summarize(rows),episodes=rows,rules=vars(rules),split=args.split,mode=args.mode,
                  ablate=args.ablate,checkpoint=None if args.mode=="heuristic" else str(args.checkpoint),
                  source_sha256=source_digest(),replays=[args.replay.as_posix()] if args.replay else [])
    write_json(args.out,report)
    print(args.mode,args.ablate,report["summary"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=["train","evaluate"])
    parser.add_argument("--config",type=Path,default=Path("configs/cognitive_pilot.json"))
    parser.add_argument("--mode",choices=["primitive","goals","heuristic"],default="goals")
    parser.add_argument("--episodes",type=int,default=32)
    parser.add_argument("--seed",type=int,default=61)
    parser.add_argument("--seconds",type=float,default=45)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--split",choices=["test","validation"],default="validation")
    parser.add_argument("--offset",type=int,default=0)
    parser.add_argument("--ablate",action="store_true")
    parser.add_argument("--dagger",action="store_true",help="Label learned goal trajectories with the local heuristic; optimize imitation only")
    args = parser.parse_args()
    if not 0<=args.seed<10000 or not 0<args.episodes<10000 or args.seconds<=0 or args.offset<0:
        parser.error("Use positive bounded episode and time budgets and a seed within 0–9999")
    if args.command=="train" and args.mode=="heuristic" or args.command=="evaluate" and args.mode!="heuristic" and not args.checkpoint:
        parser.error("Learned evaluation requires a checkpoint; the heuristic is evaluation-only")
    if args.dagger and (args.command!="train" or args.mode!="goals"):
        parser.error("DAgger applies to goal training only")
    torch.set_num_threads(2)
    rules = Rules(**json.loads(args.config.read_text(encoding="utf8"))["world"])
    (train if args.command=="train" else evaluate)(args,rules)


if __name__=="__main__":
    main()

