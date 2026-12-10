"""V5 replay, curriculum and bounded CPU training commands."""
import argparse
from collections import deque
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .v3 import atomic_save
from .v4_match import ADMINS,save
from .v5_agents import CHECKPOINT,SABOTAGE,V4_NAVIGATION,Detector,Policy5,load5
from .v5_match import DETECTORS,RUNNERS,SABOTEURS,play,setup,verify5

TEST = 5_210_000
VALID = 5_100_000


def summarize(rows):
    stats = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="seed"}
    stats["episodes"] = len(rows)
    stats["wins"] = sum(r["success"] for r in rows)
    total = len(rows)
    p = stats["success"]
    middle = (p+1.96**2/(2*total))/(1+1.96**2/total)
    margin = 1.96*((p*(1-p)+1.96**2/(4*total))/total)**.5/(1+1.96**2/total)
    stats["escape_wilson95"] = [max(0,middle-margin),min(1,middle+margin)]
    return stats


def packed(examples):
    count = len(examples)
    glen,olen = max(len(e[0]) for e in examples),max(len(e[3]) for e in examples)
    goals = np.zeros((count,glen,16),np.float32)
    opts = np.zeros((count,olen,examples[0][3].shape[-1]),np.float32)
    gmask,mask = np.zeros((count,glen),bool),np.zeros((count,olen),bool)
    for i,(row,_,_,option,*_) in enumerate(examples):
        goals[i,:len(row)],opts[i,:len(option)] = row,option
        gmask[i,:len(row)] = True
        mask[i,:len(option)] = True
    x = [torch.from_numpy(a) for a in (goals,np.stack([e[1] for e in examples]),
         np.stack([e[2] for e in examples]),gmask,opts,mask)]
    # Speech and tools are separate categorical distributions over their legal rows.
    s = torch.arange(olen).unsqueeze(0)<torch.tensor([e[4] for e in examples]).unsqueeze(-1)
    return x,s


def train_update(model,opt,data,returns=None):
    x,speech = packed(data)
    goals,values,opts = model(*x)
    voice = opts.masked_fill(~speech,-torch.inf)
    ability = opts.masked_fill(speech,-torch.inf)
    rethink = torch.tensor([e[11] for e in data],dtype=torch.bool)
    goal_labels = torch.tensor([e[5] for e in data])
    speech_labels = torch.tensor([e[6] for e in data])
    tool_labels = torch.tensor([e[4]+e[7] for e in data])
    if returns is None:
        loss = .7*F.cross_entropy(voice,speech_labels)+.45*F.cross_entropy(ability,tool_labels)
        if rethink.any():
            loss += F.cross_entropy(goals[rethink],goal_labels[rethink])
    else:
        target = torch.tensor(returns,dtype=torch.float32).clamp(-4,1)
        advantage = (target-values.detach()).clamp(-3,3)
        choose = torch.tensor([e[8] for e in data])
        spoke = torch.tensor([e[9] for e in data])
        loss = .45*F.mse_loss(values,target)
        loss -= .18*(voice.log_softmax(-1).gather(1,spoke[:,None]).squeeze(1)*advantage).mean()
        if rethink.any():
            loss -= (goals[rethink].log_softmax(-1).gather(1,choose[rethink,None]).squeeze(1)*advantage[rethink]).mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(),.6)
    opt.step()
    return float(loss.detach())


def save_training(out,model,opt,key,args,history,next_episode,best):
    payload = dict(version=5,model=model.state_dict(),optimizer=opt.state_dict(),seed=args.seed,
                   next_episode=next_episode,best=list(best),history=history,stage=args.stage)
    atomic_save(out/key,payload)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng([args.seed,1285])
    init = load5(args.initial) if args.initial else None
    model = Detector() if args.stage=="detection" else init or Policy5(V4_NAVIGATION if V4_NAVIGATION.is_file() else None)
    opt = torch.optim.Adam(model.parameters(),lr=.00024 if args.stage=="saboteur" else .0014)
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    history,resume_at,best = [],0,(-float("inf"),)
    if args.resume:
        p = torch.load(args.resume,map_location="cpu",weights_only=True)
        if p["stage"]!=args.stage or p["seed"]!=args.seed:
            raise ValueError("Resume with the same stage and seed")
        model.load_state_dict(p["model"])
        opt.load_state_dict(p["optimizer"])
        history,resume_at,best = p["history"],p["next_episode"],tuple(p["best"])
    aggregate = [deque(maxlen=4500) for _ in range(3)]
    detected = deque(maxlen=6000)
    frozen = load5(args.initial or CHECKPOINT) if args.stage in ("saboteur","detection") and (
        args.initial is not None or CHECKPOINT.is_file()) else None
    team_name = "learned" if frozen is not None else "teacher"
    start = perf_counter()
    ticks = history[-1]["ticks"] if history else 0
    transitions = history[-1]["transitions"] if history else 0
    updates = history[-1]["updates"] if history else 0
    for i in range(resume_at,resume_at+args.episodes):
        if i>resume_at and perf_counter()-start>=args.seconds:
            break
        seed = 5_000_000+200*args.seed+i
        if args.stage=="team":
            mode,n = ("classic",4) if i<6 else ("specialized",4 if i%3==0 else 5)
            difficulty = "standard" if i>=20 and i%5==0 else "calm"
            rules = setup(17,mode,n,difficulty)
            row,_,examples,_,_ = play(rules,seed,"learned",model=model.eval(),collect=True,
                                      teacher_roll=i<6 or i%3==0,sample=i>=8)
            for item in examples:
                slice_ = 2 if item[7] else 1 if item[6] else 0
                if item[11] or item[6] or item[7] or rng.random()<.18:
                    aggregate[slice_].append(item)
        elif args.stage=="saboteur":
            rules = setup(args.size,"hidden",difficulty="calm",days=3)
            row,_,_,adv,_ = play(rules,seed,team_name,saboteur="learned",model=frozen,
                                 sab_model=model.eval(),sab_collect=True,sample=True)
            if adv:
                # Exactly one terminal reward is discounted back to each sampled real decision.
                ids = rng.choice(len(adv),size=min(80,len(adv)),replace=False)
                returns = [row["saboteur_reward"]*.997**(row["ticks"]-1-adv[j][0]) for j in ids]
                loss = train_update(model,opt,[adv[j][1] for j in ids],returns)
                updates += 1
        else:
            rules = setup(args.size,"specialized" if i%3==0 else "hidden",difficulty="calm",days=3)
            row,_,_,_,examples = play(rules,seed,team_name,model=frozen,collect_detection=True)
            detected.extend(examples)
        ticks += row["ticks"]
        transitions += row["transitions"]
        if (i+1)%4!=0 and i+1!=resume_at+args.episodes:
            continue
        if args.stage=="team":
            for _ in range(12):
                batch = [group[j] for group in aggregate if group for j in rng.integers(len(group),size=42)]
                loss = train_update(model,opt,batch)
                updates += 1
            validation = [play(setup(17,"specialized",difficulty="calm"),VALID+j,
                               "learned",model=model.eval())[0] for j in range(args.validation)]
            summary = summarize(validation)
            merit = (summary["success"],summary["escaped"],summary["key_delivery"],-summary["ticks"])
        elif args.stage=="saboteur":
            validation = [play(setup(args.size,"hidden",difficulty="calm",days=3),VALID+100+j,team_name,
                               saboteur="learned",model=frozen,sab_model=model.eval())[0] for j in range(args.validation)]
            summary = summarize(validation)
            merit = (summary["saboteur_win"],summary["saboteur_reward"])
            loss = locals().get("loss",0.)
        else:
            loss = 0.
            if detected:
                for _ in range(15):
                    mini = [detected[j] for j in rng.integers(len(detected),size=128)]
                    x,y = torch.from_numpy(np.stack([d[0] for d in mini])),torch.tensor([d[1] for d in mini])
                    err = F.binary_cross_entropy_with_logits(model(x),y)
                    opt.zero_grad()
                    err.backward()
                    opt.step()
                    loss = float(err.detach())
                    updates += 1
            validation = [play(setup(args.size,"specialized" if j%3==0 else "hidden",difficulty="calm",days=3),
                               VALID+200+j,team_name,model=frozen,detection="learned",detector=model.eval())[0]
                          for j in range(args.validation)]
            summary = summarize(validation)
            merit = (summary["correct_votes"]-summary["false_votes"],summary["exposed"])
        row = dict(episodes=i+1,ticks=ticks,transitions=transitions,updates=updates,loss=loss,
                   seconds=perf_counter()-start,validation=summary)
        history.append(row)
        if merit>best:
            best=merit
            save_training(out,model,opt,"best.pt",args,history,i+1,best)
        save_training(out,model,opt,"last.pt",args,history,i+1,best)
        save(out/"run.json",dict(stage=args.stage,seed=args.seed,history=history))
        print(json.dumps(row),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    trainer = sub.add_parser("train")
    trainer.add_argument("--stage",choices=("team","saboteur","detection"),default="team")
    trainer.add_argument("--seed",type=int,default=54)
    trainer.add_argument("--size",type=int,default=17,choices=(13,17,25,31))
    trainer.add_argument("--episodes",type=int,default=40)
    trainer.add_argument("--validation",type=int,default=5)
    trainer.add_argument("--seconds",type=float,default=150)
    trainer.add_argument("--threads",type=int,default=1)
    trainer.add_argument("--initial",type=Path)
    trainer.add_argument("--resume",type=Path)
    trainer.add_argument("--out",type=Path,default=CHECKPOINT.parent)
    verify = sub.add_parser("verify")
    verify.add_argument("path",type=Path)
    for cmd in (sub.add_parser("match"),sub.add_parser("evaluate")):
        cmd.add_argument("--seed",type=int,default=TEST)
        cmd.add_argument("--size",type=int,choices=(13,17,25,31),default=17)
        cmd.add_argument("--mode",choices=("classic","specialized","hidden"),default="specialized")
        cmd.add_argument("--population",type=int,choices=(4,5))
        cmd.add_argument("--difficulty",choices=("calm","standard","hunt"),default="standard")
        cmd.add_argument("--runner",choices=RUNNERS,default="teacher")
        cmd.add_argument("--admin",choices=ADMINS,default="static")
        cmd.add_argument("--saboteur",choices=SABOTEURS,default="scripted")
        cmd.add_argument("--detection",choices=DETECTORS,default="heuristic")
        cmd.add_argument("--days",type=int,default=5)
        cmd.add_argument("--count",type=int,default=16)
        cmd.add_argument("--communication",choices=("on","off","no-intents","delayed","deaf"),default="on")
        cmd.add_argument("--homogeneous",action="store_true")
        cmd.add_argument("--disable",default="")
        cmd.add_argument("--food",action="store_true")
        cmd.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command=="train":
        train(args)
        return
    if args.command=="verify":
        verify5(json.loads(args.path.read_text(encoding="utf8")))
        print("Reconstructed V5 replay")
        return
    rules = setup(args.size,args.mode,args.population,args.difficulty,days=args.days,food=args.food,
                  communication=args.communication!="off",intents=args.communication!="no-intents",
                  delivery_delay=3 if args.communication=="delayed" else 1,capabilities=not args.homogeneous,
                  disabled=args.disable)
    start = perf_counter()
    if args.command=="match":
        row,replay,*_ = play(rules,args.seed,args.runner,args.admin,args.saboteur,args.detection,record=True,
                             shuffled=args.communication=="deaf")
        save(args.out,replay)
        print(json.dumps(row))
    else:
        model = load5(CHECKPOINT) if args.runner=="learned" else None
        sab = load5(SABOTAGE) if args.mode=="hidden" and args.saboteur=="learned" else None
        rules_rows = [play(rules,args.seed+i,args.runner,args.admin,args.saboteur,args.detection,
                           model=model,sab_model=sab,shuffled=args.communication=="deaf")[0] for i in range(args.count)]
        report = dict(rules=asdict(rules),rows=rules_rows,summary=summarize(rules_rows),seconds=perf_counter()-start,
                      policy=args.runner,saboteur=args.saboteur,administrator=args.admin,detector=args.detection,
                      received_messages=args.communication)
        save(args.out,report)
        print(json.dumps(report["summary"]))


if __name__=="__main__":
    main()
