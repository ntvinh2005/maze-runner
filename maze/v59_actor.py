"""Decentralized candidate policy with a frozen C2 tactical executor."""
from dataclasses import dataclass
from math import log1p

import numpy as np
import torch
from torch import nn

from .strategic import Goal
from .v56 import Mind56

GOALS=("frontier","key","exit","glade","wait","eat","rest","sleep","collect_food",
       "deliver_food","plant","tend","harvest","approach")
TOOLS=("pack","eat_ration","eat_store","rest","sleep","wake","give_food","hold",
       "offer","accept","drop","climb","leave_maze","unlock_exit","plant","tend","harvest")
VOICE=("KEY_FOUND","EXIT_FOUND","EXIT_UNLOCKED","FOOD_REQUEST","OFFER_FOOD","THREAT_REPORT",
       "TASK_PROPOSAL","TASK_ACCEPT","TASK_REJECT","TASK_CANCEL","ROUTE_UPDATE",
       "REQUEST_INFORMATION","CURRENT_GOAL","TASK_COMPLETE","EXHAUSTED")
TASKS=("expedition","escort","food","rendezvous","resource","evacuate")
PEER_WIDTH=17
FEATURES=6+len(GOALS)+len(TOOLS)+len(VOICE)+len(TASKS)+29
MODEL_SCHEMA=1


@dataclass(frozen=True)
class Decision:
    kind: str
    index: int=0
    peer: int | None=None


class Actor59(nn.Module):
    def __init__(self):
        super().__init__()
        self.reference_bias=2.8
        self.teammate=nn.Sequential(nn.Linear(PEER_WIDTH,16),nn.Tanh(),nn.Linear(16,12),nn.Tanh())
        self.rank=nn.Sequential(nn.Linear(FEATURES+24,48),nn.Tanh(),nn.Linear(48,1))
        nn.init.zeros_(self.rank[-1].bias)
        nn.init.normal_(self.rank[-1].weight,std=.01)

    def forward(self,features,peers,pool):
        # Feature rows and peer pooling contain no critic input or actor identity.
        embedding=self.teammate(peers)*peers[...,0:1]
        team=self.teammate(pool)*pool[...,0:1]
        team=team.sum(-2,keepdim=True)/pool[...,0].sum(-1).clamp(min=1)[...,None,None]
        team=team.expand(*features.shape[:-1],team.shape[-1])
        return self.rank(torch.cat((features,embedding,team),-1)).squeeze(-1)+features[...,0]*self.reference_bias


class Critic59(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(14,48),nn.Tanh(),nn.Linear(48,1))


def bits(names,kind):
    return [float(k==kind) for k in names]


class Mind59(Mind56):
    def __init__(self,schedule,actor,*,record=False,training=False,interval=6,history="full"):
        super().__init__("c2",schedule,"b2",record)
        self.actor=actor
        self.training=training
        self.interval=interval
        self.history=history
        self.option=None
        self.trace59=None
        self.execution=None
        self.detail=None
        self.model_choice=None
        self.requested_tool=None

    def prepare_goals(self,v,goals,risk):
        goals=super().prepare_goals(v,goals,risk)
        if v["threats"] or v["climbing"] or v["needs"] and (
                v["needs"]["exhausted"] or v["needs"]["starved"] or v["needs"]["activity"]!="awake"):
            return goals
        positions={j:tuple(a+b for a,b in zip(self.position,d)) for j,d,_ in v["team"]}
        for plan in v.get("local_tasks",()):
            if plan["status"]!="committed":
                continue
            peer=plan["partner"] if plan["initiator"]==v["id"] else plan["initiator"]
            if peer not in positions:
                positions[peer]=tuple(a-b for a,b in zip(plan["target"],self.origin))
        self.partners={}
        for peer,cell in positions.items():
            if cell not in self.routes or cell==self.position:
                continue
            route=self.routes[cell].route
            self.partners[len(goals)]=peer
            goals=[*goals,Goal("approach",cell,route,self.route_costs[cell],
                                sum(risk.get(p,0) for p in route),0.)]
        return goals

    def features_for(self,v,goal,base,choice,option,home):
        travel=self.routes[goal.target]
        eta=travel.arrival-v["tick"]
        n=v["needs"] or {}
        delta=travel.steps if self.schedule.climb_walking_charge else travel.steps-2*travel.climbs
        cost=eta*self.schedule.energy_tick+delta*self.schedule.energy_step+travel.climbs*self.schedule.climb_energy
        hunger=eta*self.schedule.hunger_tick+travel.steps*self.schedule.hunger_step
        gi=goal.kind if choice.kind in ("goal","resume","reference") else None
        ti=self.tools59[choice.index][0] if choice.kind=="tool" else None
        voice=self.messages59[choice.index] if choice.kind=="speech" else None
        task=voice.task if voice is not None else None
        storage=self.resources.get("store")
        home_eta=home.arrival-v["tick"] if home else None
        days=self.schedule.cycle if v["night"] else self.schedule.daylight
        dist=max(1,self.schedule.size)
        same=goal.kind==base.kind and goal.target==base.target
        return [*bits(("reference","goal","tool","speech","resume","terminate"),choice.kind),
                *bits(GOALS,gi),*bits(TOOLS,ti),*bits(VOICE,voice.kind if voice else None),*bits(TASKS,task),
                eta/dist,log1p(eta)/6,travel.steps/dist,cost/100,hunger/100,travel.risk,
                min(1.,travel.stale/dist),v["left"]/days,v["remaining"]/self.schedule.horizon,
                n.get("energy",100)/100,n.get("satiety",100)/100,v["health"]/3,
                n.get("ration",0),float(v["night"]),float(bool(v["threats"])),float(v["held"]),
                float(v["unlocked"]),float(v["acquired"]),-1 if home_eta is None else home_eta/dist,
                float(same),float(option is not None),self.schedule.size/51,
                min(1.,len(v.get("local_tasks",()))/4),float(n.get("starved",False)),
                float(n.get("exhausted",False)),float(bool(storage)),min(1.,(storage[1] or 0)/12) if storage else 0.,
                (n.get("energy",100)-cost)/100,(n.get("satiety",100)-hunger)/100]

    def select_goal(self,v,goals,logits,rng,sample):
        # The old head receives old candidates and is still the reference choice.
        legacy=[i for i,g in enumerate(goals) if g.kind!="approach"]
        base=max(legacy,key=lambda i:float(logits[i])) if self.keep is None else self.keep
        self.model_choice=None
        old=self.option
        tick=v["tick"]
        limit=old["review"] if old else tick
        current=None
        if old:
            if old["peer"] is not None:
                current=next((j for j,p in self.partners.items() if p==old["peer"]),None)
            else:
                current=next((j for j,g in enumerate(goals) if (g.kind,g.target)==old["goal"]),None)
            if current is not None and not goals[current].route:
                current=None
            if current is None:
                self.detail=dict(event="terminate",tick=tick,**{k:old[k] for k in ("start","kind","target","peer")})
                self.option=None
        danger=bool(v["threats"]) or v["climbing"] or bool(v["needs"] and (
            v["needs"]["exhausted"] or v["needs"]["starved"]))
        if current is not None and danger:
            self.detail=dict(event="suspend",tick=tick,kind=old["kind"],target=old["target"],peer=old["peer"],start=old["start"])
            return base
        if current is not None and tick<limit:
            self.detail=dict(event="continue",tick=tick,kind=old["kind"],target=old["target"],peer=old["peer"],start=old["start"])
            return current
        menu=[Decision("reference",base)]
        if current is not None:
            menu.append(Decision("resume",current,old["peer"]))
        for j,goal in enumerate(goals):
            if j not in (base,current) and (goal.route or goal.kind in ("wait","rest","sleep")):
                menu.append(Decision("goal",j,self.partners.get(j)))
        for j,(kind,peer) in enumerate(self.tools59):
            if kind in TOOLS and kind!="climb":
                menu.append(Decision("tool",j,peer if kind in ("give_food","offer","accept") else None))
        for j,p in enumerate(self.messages59):
            if p.kind in VOICE:
                menu.append(Decision("speech",j,p.recipient))
        home=self.known_home()
        features=np.asarray([self.features_for(v,goals[c.index] if c.kind in ("goal","resume","reference") else goals[base],
                                             goals[base],c,old,home) for c in menu],np.float32)
        peers=dict(self.peers59)
        empty=[0.]*PEER_WIDTH
        p=np.asarray([peers.get(c.peer,empty) for c in menu],np.float32)
        pool=np.asarray([row for _,row in self.peers59],np.float32)
        with torch.inference_mode():
            scores=self.actor(torch.from_numpy(features),torch.from_numpy(p),torch.from_numpy(pool))
            logp=scores.log_softmax(-1).numpy()
        idx=int(rng.choice(len(menu),p=np.exp(logp)/np.exp(logp).sum())) if self.training else int(logp.argmax())
        choice=menu[idx]
        self.model_choice=choice
        self.trace59=(features,p,pool,idx,float(logp[idx]))
        selected=choice.index if choice.kind in ("goal","resume","reference") else base
        goal=goals[selected]
        if choice.kind in ("goal","resume") and goal.route and self.interval>1:
            target=tuple(a+b for a,b in zip(goal.target,self.origin))
            if choice.kind=="resume":
                self.option["review"]=tick+self.interval
            else:
                self.option=dict(goal=(goal.kind,goal.target),kind=goal.kind,target=target,peer=choice.peer,
                                 start=tick,review=tick+self.interval)
            self.detail=dict(event="resume" if choice.kind=="resume" else "initiate",kind=goal.kind,target=target,
                             peer=choice.peer,tick=tick,start=self.option["start"],
                             eta=self.routes[goal.target].arrival-tick,logp=float(logp[idx]))
        else:
            self.option=None
            code=self.tools59[choice.index][0] if choice.kind=="tool" else (
                self.messages59[choice.index].kind if choice.kind=="speech" else goal.kind)
            self.detail=dict(event="decision",kind=choice.kind,tick=tick,selected=code,peer=choice.peer,
                             logp=float(logp[idx]),ended=old["start"] if old else None)
        return selected

    def encode52(self,messages,tools,v,goal):
        indices=[j for j,m in enumerate(messages) if m.task is None]
        ordinary=[messages[j] for j in indices]
        old=super().encode52(ordinary,tools,v,goal)
        result=np.zeros((len(messages)+len(tools),old.shape[1]),dtype=old.dtype)
        result[indices]=old[:len(indices)]
        result[len(messages):]=old[len(indices):]
        return result

    def select_options(self,logits,voices,rng,sample):
        old=logits.clone()
        for j,message in enumerate(self.messages59):
            if message.task is not None:
                old[j]=-torch.inf
        voice,tool=super().select_options(old,voices,rng,sample)
        choice=self.model_choice
        if choice and choice.kind=="speech":
            voice=choice.index
        if choice and choice.kind=="tool":
            tool=choice.index
            self.requested_tool=tool
        return voice,tool

    def decide(self,v,messages,tools,*args,**kwargs):
        self.trace59=self.detail=self.model_choice=self.requested_tool=None
        self.partners={}
        self.tools59,self.messages59=tools,messages
        action,entry,belief=super().decide(v,messages,tools,*args,**kwargs)
        if self.detail is not None:
            self.detail.update(tool=tools[action.tool][0], speech=messages[action.speak].kind,
                               tactical_override=self.last_intervention==v["tick"],
                               interaction_overridden=self.requested_tool is not None and self.requested_tool!=action.tool)
        return action,entry,belief
