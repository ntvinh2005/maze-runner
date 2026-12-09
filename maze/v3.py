"""Bounded CPU curriculum, aggregated imitation and strategic policy-gradient trials."""
import argparse
from collections import deque
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.distributions import Categorical

from .cognitive_run import Team
from .cognition import GoalPolicy
from .evaluate import EVAL_START, episode, summarize, verify_replay, write_json
from .policies import Administrator
from .strategic import FEATURES, Strategy, StrategicTeam
from .train import Training, hardware, load_policy, optimize as admin_optimize, source_digest
from .world import Rules


def load_model(path):
    model = Strategy()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    return model.eval()


def play(rules,seed,model,admin="static",*,record=False,sampled=False,planner="risk",
         communication="normal",label=None,admin_rollout=None):
    team = StrategicTeam(rules,model,np.random.default_rng([seed,341]),record=record,sampled=sampled,planner=planner)
    labels = {"runner":label or ("V3 teacher · scripted" if model is None else "V3 strategic · learned"),
              "admin":admin if isinstance(admin,str) else "Administrator · learned"}
    row,replay = episode(rules,seed,"reference",admin,record=record,labels=labels,controller=team,
                         greedy=admin_rollout is None,communication=communication,admin_rollout=admin_rollout)
    return row,replay,team


class Aggregated:
    def __init__(self):
        self.groups = [deque(maxlen=4096) for _ in range(4)]

    def add(self,entries):
        for d,target,_ in entries:
            state = d["state"]
            stage = 3 if d["goal"][0]=="plate" or any(g[0]=="plate" for g in d["candidates"]) else (
                2 if state[2] or 0<=state[1]<.18 and state[9]>=0 else 1 if state[3] else 0)
            self.groups[stage].append((d,target))

    def sample(self,rng,n):
        groups = [group for group in self.groups if group]
        return [group[i] for group in groups for i in rng.integers(len(group),size=max(1,n//len(groups)))]

    def sizes(self):
        return [len(g) for g in self.groups]


def batch(entries):
    n = len(entries)
    longest = max(len(d["features"]) for d,_ in entries)
    features = np.zeros((n,longest,FEATURES),np.float32)
    mask = np.zeros((n,longest),bool)
    for i,(d,_) in enumerate(entries):
        length = len(d["features"])
        features[i,:length] = d["features"]
        mask[i,:length] = True
    states = np.stack([d["state"] for d,_ in entries])
    radio = np.stack([d["radio_mask"] for d,_ in entries])
    return tuple(torch.from_numpy(a) for a in (features,states,mask,radio))


def update(model,optimizer,entries,*,reinforce=False):
    x,state,legal,radio_legal = batch(entries)
    scores,values,radio = model(x,state,legal)
    goals,signals = Categorical(logits=scores),Categorical(logits=radio.masked_fill(~radio_legal,-torch.inf))
    teacher = torch.tensor([d["teacher"] for d,_ in entries])
    radio_teacher = torch.tensor([d["radio_teacher"] for d,_ in entries])
    imitation = -goals.log_prob(teacher).mean()-.25*signals.log_prob(radio_teacher).mean()
    loss = imitation
    if reinforce:
        target = torch.tensor([g for _,g in entries],dtype=torch.float32)
        advantage = target-values.detach()
        chosen = torch.tensor([d["index"] for d,_ in entries])
        sent = torch.tensor([d["radio_action"] for d,_ in entries])
        logp = goals.log_prob(chosen)+signals.log_prob(sent)
        loss = -(logp*advantage).mean()+.35*(values-target).square().mean()+.6*imitation
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
    optimizer.step()
    return float(loss.detach()),float(imitation.detach())


def atomic_save(path,payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload,temp)
    temp.replace(path)


def train(args,rules):
    args.out.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    model = load_model(args.initial) if args.initial else Strategy()
    optimizer = torch.optim.Adam(model.parameters(),lr=.0001 if args.reinforce else .0015)
    data = Aggregated()
    revision = source_digest()
    start = time.perf_counter()
    rows = []
    ticks = count = transitions = best = 0
    while ticks<args.ticks and time.perf_counter()-start<args.seconds:
        upcoming = count+8
        completed = [play(rules,args.seed*100_000+i,model,args.admin,sampled=True)
                     for i in range(count,upcoming)]
        count = upcoming
        ticks += sum(r["ticks"] for r,_,_ in completed)
        entries = [entry for _,_,team in completed for entry in team.returns()]
        transitions += sum(d["duration"] for d,_,_ in entries)
        data.add(entries)
        if args.reinforce:
            losses = [update(model,optimizer,[(d,g) for d,g,_ in entries],reinforce=True)]
        else:
            losses = [update(model,optimizer,data.sample(rng,256)) for _ in range(4)]
        row = dict(ticks=ticks,episodes=count,agent_transitions=transitions,loss=float(np.mean(losses,axis=0)[0]),
                   imitation_loss=float(np.mean(losses,axis=0)[1]),dataset=data.sizes(),elapsed=time.perf_counter()-start)
        if not rows or ticks//6000>rows[-1]["ticks"]//6000 or ticks>=args.ticks:
            validation = [play(rules,EVAL_START["validation"]+i,model,args.admin)[0] for i in range(16)]
            wins = sum(r["success"] for r in validation)
            row["validation_wins"] = wins
            checkpoint = dict(model=model.state_dict(),rules=asdict(rules),optimizer=optimizer.state_dict(),
                              ticks=ticks,seed=args.seed,source_sha256=revision,
                              training="conservative policy gradient" if args.reinforce else "aggregated imitation")
            atomic_save(args.out/f"ticks-{ticks}.pt",checkpoint)
            if not (args.out/"best.pt").exists() or wins>best:
                atomic_save(args.out/"best.pt",checkpoint)
                best = wins
        rows.append(row)
        if "validation_wins" in row:
            print(json.dumps(row),flush=True)
        write_json(args.out/"metrics.json",rows)
    atomic_save(args.out/"last.pt",dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                                      rules=asdict(rules),ticks=ticks,seed=args.seed,
                                      training="policy gradient" if args.reinforce else "aggregated imitation"))
    write_json(args.out/"run.json",dict(rows=rows,ticks=ticks,episodes=count,transitions=transitions,
                                      seconds=time.perf_counter()-start,seed=args.seed,initial=str(args.initial),
                                      reinforce=args.reinforce,admin=args.admin,best_validation=best,
                                      rules=asdict(rules),source_sha256=revision,
                                      hardware=hardware("cpu",model,Administrator())))


def evaluation(args,rules):
    model = load_model(args.checkpoint) if args.checkpoint else None
    if args.untrained:
        torch.manual_seed(args.seed)
        model = Strategy().eval()
    v2 = None
    if args.v2:
        v2 = GoalPolicy()
        v2.load_state_dict(torch.load(args.v2,weights_only=True)["model"])
    admin = load_policy(args.admin_checkpoint,"admin","cpu") if args.admin_checkpoint else args.admin
    name = args.label or ("V3 untrained · random weights" if args.untrained else
                          f"V3 learned · {args.checkpoint.parent.name}" if args.checkpoint else "V3 teacher · scripted")
    kwargs = dict(model=model,admin=admin,planner=args.planner,communication=args.communication,label=name)
    def visit(seed,record=False):
        if v2 is None:
            return play(rules,seed,record=record,**kwargs)
        team = Team(rules.runners,"goals",v2,np.random.default_rng(seed+331),
                    greedy=True,record=record,gamma=rules.gamma)
        row,replay = episode(rules,seed,"reference",admin,record=record,controller=team,
                             labels={"runner":"V2 DAgger-style · learned","admin":args.admin})
        return row,replay,team
    seeds = range(EVAL_START[args.split]+args.offset,EVAL_START[args.split]+args.offset+args.episodes)
    rows = [visit(seed)[0] for seed in seeds]
    summary = summarize(rows)
    summary["survival"] = 1-sum(r.get("eliminated",0) for r in rows)/sum(r["runners"] for r in rows)
    summary["blocked"] = sum(r["cognitive"].get("blocked",0) for r in rows)
    summary["reconsidered"] = sum(r["cognitive"].get("reconsiders",0) for r in rows)
    replays = []
    if args.replay:
        successes = [r for r in rows if r["success"]]
        failures = [r for r in rows if not r["success"]]
        choices = [("first",rows[0])]
        if successes:
            choices += [("success",max(successes,key=lambda r:(r["edits"],r.get("patrol_hits",0),r["ticks"])))]
        if failures:
            choices += [("failure",max(failures,key=lambda r:(r["escaped"],r.get("patrol_hits",0),r["ticks"])))]
        for kind,entry in choices:
            path = args.replay/f"{kind}.json"
            _,replay,_ = visit(entry["seed"],record=True)
            # Retain the worst/best illustrations next to the unfiltered aggregate.
            write_json(path,replay)
            verify_replay(json.loads(path.read_text(encoding="utf8")))
            replays.append(path.as_posix())
    write_json(args.out,dict(summary=summary,episodes=rows,rules=asdict(rules),split=args.split,
                             checkpoint=str(args.checkpoint or args.v2),untrained_seed=args.seed if args.untrained else None,
                             admin=args.admin,
                             admin_checkpoint=str(args.admin_checkpoint),planner=args.planner,
                             communication=args.communication,replays=replays,source_sha256=source_digest()))
    print(args.out,summary,flush=True)


def train_admin(args,rules):
    if not args.checkpoint or not rules.budget:
        raise ValueError("Administrator training needs a frozen Runner and modification budget")
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    runner = load_model(args.checkpoint)
    model = Administrator(32)
    optimizer = torch.optim.Adam(model.parameters(),lr=.0003)
    cfg = Training(width=32,epochs=3,minibatch=32)
    frozen = {k:v.clone() for k,v in runner.state_dict().items()}
    atomic_save(args.out/"initial.pt",dict(admin=model.state_dict(),training={"width":32},seed=args.seed))
    start = time.perf_counter()
    history,steps,ticks,num = [],0,0,0
    while ticks<args.ticks and time.perf_counter()-start<args.seconds:
        trajectory = []
        wins = 0
        for i in range(12):
            samples = []
            row,_,_ = play(rules,args.seed*100_000+num,runner,model,admin_rollout=samples)
            num += 1
            trajectory.append(samples)
            steps += len(samples)
            ticks += row["ticks"]
            wins += int(row["success"])
        scores,_ = admin_optimize(trajectory,rules,cfg,model,optimizer,"admin","cpu",rng)
        history.append(dict(episodes=num,ticks=ticks,admin_decisions=steps,runner_wins=wins,**scores))
        atomic_save(args.out/"last.pt",dict(admin=model.state_dict(),training={"width":32},ticks=ticks,
                                         optimizer=optimizer.state_dict(),rules=asdict(rules),seed=args.seed))
        print(history[-1],flush=True)
    if any(not torch.equal(v,frozen[k]) for k,v in runner.state_dict().items()):
        raise RuntimeError("Frozen Runner changed during Administrator training")
    write_json(args.out/"run.json",dict(rows=history,seed=args.seed,ticks=ticks,admin_decisions=steps,
                                      episodes=num,seconds=time.perf_counter()-start,rules=asdict(rules),
                                      frozen_runner=str(args.checkpoint),source_sha256=source_digest()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=("train","evaluate","train-admin"))
    parser.add_argument("--config",type=Path,default=Path("configs/v3_survival.json"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--initial",type=Path)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--v2",type=Path)
    parser.add_argument("--admin-checkpoint",type=Path)
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--label")
    parser.add_argument("--seed",type=int,default=71)
    parser.add_argument("--ticks",type=int,default=100000)
    parser.add_argument("--seconds",type=float,default=180)
    parser.add_argument("--episodes",type=int,default=64)
    parser.add_argument("--offset",type=int,default=0)
    parser.add_argument("--split",choices=("test","validation"),default="test")
    parser.add_argument("--admin",default="static",choices=("static","random","delay"))
    parser.add_argument("--planner",default="risk",choices=("risk","bfs"))
    parser.add_argument("--communication",default="normal",choices=("normal","disabled","fresh","shuffled","no-intentions"))
    parser.add_argument("--reinforce",action="store_true")
    parser.add_argument("--untrained",action="store_true")
    args = parser.parse_args()
    if min(args.ticks,args.episodes,args.seconds)<=0 or not 0<=args.seed<1000 or not 0<=args.offset<100_000_000:
        parser.error("Expected positive budgets and an in-range seed and offset")
    if args.out.exists() or (args.replay and args.replay.exists()):
        parser.error("Choose a new output path")
    if args.untrained and (args.command!="evaluate" or args.checkpoint or args.v2):
        parser.error("Untrained evaluation initializes its own Runner weights")
    torch.set_num_threads(2)
    rules = Rules(**json.loads(args.config.read_text(encoding="utf8"))["world"])
    {"train":train,"train-admin":train_admin,"evaluate":evaluation}[args.command](args,rules)


if __name__=="__main__":
    main()

