"""Controlled economy, resource assistance and bounded Warden counterfactuals."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .v4_match import save
from .v4_world import manhattan
from .v5 import summarize
from .v5_agents import Detector
from .v5_world import Action
from .v3 import atomic_save
from .v52_agents import load52
from .v52_match import Session52,play,setup,verify52
from .world import MOVES


def one_tool(w,i,kind,target=None,speak=0):
    index=next((j for j,t in enumerate(w.tools(i)) if t==(kind,target)),0)
    return Action(tool=index,speak=speak)


def towards(w,i,target):
    p=w.positions[i]
    choices=[(manhattan(target,(p[0]+a,p[1]+b)),k) for k,(a,b) in enumerate(MOVES)
             if w.edge(p,(p[0]+a,p[1]+b))]
    return Action(move=min(choices)[1])


def assistance(w):
    provider=w.positions.index(w.store)
    receiver=next(j for j,p in enumerate(w.positions) if j!=provider and manhattan(p,w.store)==1)
    actions=[Action() for _ in w.positions]
    if w.tick==0:
        actions[provider]=one_tool(w,provider,"pack")
        say=next((j for j,p in enumerate(w.dialogue.offers(w,receiver)) if p.kind=="FOOD_REQUEST"),0)
        actions[receiver]=one_tool(w,receiver,"rest",speak=say)
    if w.tick==1:
        actions[provider]=one_tool(w,provider,"give_food",receiver)
    if w.tick==2:
        actions[receiver]=one_tool(w,receiver,"eat_ration")
    if w.tick>=3:
        for i,p in enumerate(w.positions):
            if w.activity[i]=="awake" and w.energy[i]<50:
                actions[i]=one_tool(w,i,"rest")
            elif p==w.store and w.food and w.satiety[i]<35:
                actions[i]=one_tool(w,i,"eat_store")
    return actions


def economy_control(period,workers=1):
    def controls(w):
        actions=[]
        for i,p in enumerate(w.positions):
            if p==w.store and w.food and w.satiety[i]<48:
                act=one_tool(w,i,"eat_store")
            elif i<workers and period:
                if w.rations[i] and w.satiety[i]<43:
                    act=one_tool(w,i,"eat_ration")
                elif w.exhausted[i] or (w.energy[i]<22 and w.activity[i]=="awake"):
                    act=one_tool(w,i,"rest")
                elif w.activity[i]=="rest":
                    act=one_tool(w,i,"wake") if w.energy[i]>=88 else Action()
                elif (w.satiety[i]<26 and not w.rations[i]) or (not w.rations[i] and w.food>2 and p==w.store):
                    act=one_tool(w,i,"pack") if p==w.store else towards(w,i,w.store)
                elif not w.starved[i]:
                    j=min(range(len(w.crops)),key=lambda k:(
                        {"ready":0,"empty":1,"harvested":1,"planted":2,"growing":2}[w.crops[k].status],
                        i!=k%workers,-w.crops[k].age,manhattan(p,w.crops[k].cell),k))
                    c=w.crops[j]
                    kind={"ready":"harvest","empty":"plant","harvested":"plant","planted":"tend","growing":"tend"}[c.status]
                    act=(one_tool(w,i,kind,j) if p==c.cell else towards(w,i,c.cell)) if w.tick%period==0 else Action()
                else:
                    act=Action()
            else:
                act=towards(w,i,w.store) if p!=w.store else Action()
            actions.append(act)
        return actions
    return controls


def economy(count):
    output={}
    for n in (4,5):
        for label,period in (("none",0),("part-time",4),("regular",2),("every-tick",1)):
            settings=setup(17,"farming",population=n,box_every=0,days=3)
            rows=[play(settings,5_631_000+j,control=economy_control(period))[0] for j in range(count)]
            output[f"{n}/{label}"]=dict(rows=rows,summary=summarize(rows))
    return output


def warden_audit(count,checkpoint):
    start=perf_counter()
    model=load52(checkpoint) if checkpoint else None
    runner="learned" if model else "teacher"
    groups={k:[] for k in ("mimic","passive","random","scripted","mimic-auto")}
    branches=[]
    for j in range(count):
        seed=5_635_200+j
        rules=setup(17,"light","hidden",days=3)
        for name in groups:
            group_rules=rules if name!="mimic-auto" else setup(17,"light","hidden",days=3,explicit_unlock=False)
            style="mimic" if name=="mimic-auto" else name
            groups[name].append(play(group_rules,seed,runner,warden=style,model=model)[0])
        if j>=6:
            continue
        s=Session52(rules,seed)
        while not s.world.done and s.world.tick<42:
            actions,_=s.actions(model,None,runner,"mimic",None,"heuristic")
            s.world.step5(actions)
            if s.world.carrier==s.world.saboteur:
                break
        if s.world.done:
            continue
        branch=dict(seed=seed,tick=s.world.tick,warden_holds_key=s.world.carrier==s.world.saboteur)
        for style in ("mimic","passive","scripted"):
            branch[style]=play(rules,seed,runner,warden=style,model=model,session=deepcopy(s))[0]
        branches.append(branch)
    return dict(seconds=perf_counter()-start,runner=runner,groups={
                k:dict(rows=v,summary=summarize(v)) for k,v in groups.items()},branches=branches)


def detection_audit(count,checkpoint):
    start=perf_counter()
    torch.manual_seed(57)
    model=Detector()
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    rules=[setup(17,"light",mode,5,days=2) for mode in ("specialized","hidden")]
    entries=[]
    train_seeds=[5_640_000+j for j in range(count*2)]
    for j,seed in enumerate(train_seeds):
        entries.extend(play(rules[j%2],seed,collect_detection=True)[2][::5])
    x=torch.tensor(np.stack([a for a,_ in entries]))
    y=torch.tensor([b for _,b in entries])
    for _ in range(90):
        i=torch.randint(len(y),(192,))
        loss=F.binary_cross_entropy_with_logits(model(x[i]),y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    if checkpoint:
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        atomic_save(checkpoint,dict(version=5,model=model.state_dict()))
    seeds=[5_645_000+j for j in range(count)]
    report={}
    test_x,test_y=[],[]
    for label,settings in zip(("all-loyal","hidden"),rules):
        for policy in ("learned","heuristic","random"):
            rows=[]
            for seed in seeds:
                row,_,e=play(settings,seed,detection=policy,
                             detector=model.eval(),collect_detection=policy=="learned")
                rows.append(row)
                test_x.extend(a for a,_ in e[::5])
                test_y.extend(b for _,b in e[::5])
            report[f"{label}/{policy}"]={"rows":rows,"summary":summarize(rows)}
    truth=np.asarray(test_y)
    with torch.inference_mode():
        pred=model(torch.tensor(np.stack(test_x))).sigmoid().numpy()
    prior=float(y.mean())
    return dict(seconds=perf_counter()-start,train_seeds=train_seeds,seeds=seeds,training_examples=len(y),
                test_examples=len(truth),updates=90,training_prior=prior,brier=float(np.mean((pred-truth)**2)),
                prior_brier=float(np.mean((prior-truth)**2)),groups=report)


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("economy","aid","warden","detection"))
    p.add_argument("--count",type=int,default=6)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.task=="aid":
        rules=setup(17,"farming",days=1,initial_satiety=22,initial_energy=0)
        row,data,_=play(rules,8104,record=True,control=assistance,control_label="Food assistance fixture · scripted")
        assert row["food_transfers"] and verify52(json.loads(json.dumps(data)))
        save(args.out,data)
        print(json.dumps(row))
    elif args.task=="economy":
        result=economy(args.count)
        save(args.out,result)
        print(json.dumps({k:{x:v["summary"][x] for x in ("food_produced","food_consumed","farm_ticks","hungry_ticks")}
                          for k,v in result.items()}))
    elif args.task=="warden":
        result=warden_audit(args.count,args.checkpoint)
        save(args.out,result)
        print(json.dumps({k:{x:v["summary"][x] for x in ("wins","escaped","survived","saboteur_win","no_escape")}
                          for k,v in result["groups"].items()}))
    else:
        result=detection_audit(args.count,args.checkpoint)
        save(args.out,result)
        print(json.dumps({k:result[k] for k in ("test_examples","updates","brier","prior_brier")}))


if __name__=="__main__":
    main()
