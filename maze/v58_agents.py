"""Outcome-valued decisions above the fixed C2 tactical controller."""
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from .strategic import Goal
from .v4_world import manhattan
from .v56 import Mind56
from .v56_navigation import estimate
from .v57_agents import ACTIONS, Choice, MacroMind
from .v57_tasks import KINDS

GOALS=("frontier","key","exit","glade","team","eat","rest","sleep","collect_food","deliver_food")
CAPS=("sprinter","scout","guardian","climber","sentinel","ordinary")
WEIGHTS=(1.,1.,.35,.30)
MARGIN=.08


@dataclass(frozen=True)
class Option:
    choice: Choice
    task_id: int | None = None
    point: tuple | None = None
    goal_index: int | None = None


class PlanValue(nn.Module):
    def __init__(self,width=None):
        super().__init__()
        self.margin=MARGIN
        self.layers=nn.Sequential(nn.Linear(WIDTH if width is None else width,48),nn.SiLU(),
                                  nn.Linear(48,32),nn.SiLU(),nn.Linear(32,len(WEIGHTS)))

    def forward(self,rows):
        return self.layers(rows)

    def values(self,rows):
        with torch.inference_mode():
            predicted=self(torch.as_tensor(rows,dtype=torch.float32)).numpy()
        return predicted-predicted[:1]


def load_value(payload):
    if payload.get("schema")!=58:
        raise ValueError("Expected a V5.8 plan value checkpoint")
    model=PlanValue()
    model.load_state_dict({name:torch.as_tensor(weight) for name,weight in payload["model"].items()})
    model.margin=float(payload.get("margin",MARGIN))
    if not 0<=model.margin<=.5:
        raise ValueError("Invalid margin in plan value checkpoint")
    return model.eval()


def relative(point,origin):
    return point[0]-origin[0],point[1]-origin[1]


def option_features(mind,v,option,independent):
    choice=option.choice
    point=option.point
    plan=mind.routes.get(point)
    n=v["needs"] or {}
    peer=next(((cell,held) for j,cell,held in v["team"] if j==choice.peer),None)
    capability=v["known_capabilities"].get(choice.peer)
    own_plan=next((p for p in v["local_tasks"] if p["id"]==option.task_id),None)
    requests=[e for e in mind.social if e["runner"]==choice.peer and v["tick"]-e["received"]<=20]
    assistance=any(e["type"] in ("FOOD_REQUEST","REQUEST_HELP") or e.get("task")=="food" for e in requests)
    travel=estimate(plan,mind.known_shelter,v,mind.nav) if plan is not None else {}
    goal_time=mind.routes[independent.target].arrival-v["tick"]
    eta=travel.get("ticks",0)
    arrival_energy=travel.get("energy")
    arrival_satiety=travel.get("satiety")
    uncertainty=point is None or (choice.cell is not None and point!=relative(choice.cell,mind.origin))
    displacement=manhattan(point,independent.target)/16 if point is not None else 1.
    home=travel.get("home_ticks")
    closing=any(p in (plan.route if plan is not None else ()) for p in mind.local_warning)
    return np.asarray([*(choice.action==key for key in ACTIONS),*(choice.task==key for key in KINDS),
             *(independent.kind==key for key in GOALS),*(capability==key for key in CAPS),
             *(v["capability"]==key for key in CAPS),
             min(eta,80)/64,min(goal_time,80)/64,(eta-goal_time)/64,displacement,
             v["left"]/mind.schedule.cycle,v["remaining"]/mind.schedule.horizon,v["night"],
             bool(v["threats"]),len(v["threats"])/4,closing,v["warning"],v["stagger"]/4,v["climbing"],
             n.get("energy",100)/100,n.get("satiety",100)/100,n.get("ration",0),v["health"]/v["max_health"],
             (arrival_energy if arrival_energy is not None else 100)/100,
             (arrival_satiety if arrival_satiety is not None else 100)/100,
             (home if home is not None else 80)/64,travel.get("return_feasible") is True,
             uncertainty,travel.get("risk",0)/10,travel.get("stale",0)/16,
             (manhattan(choice.cell,v["anchor"])/24 if choice.cell is not None else 0),
             manhattan((0,0),peer[0])/10 if peer else 1.,bool(peer and peer[1]),assistance,
             v["held"],v["unlocked"],bool(mind.exit_information),bool(v["acquired"]),
             len(v["local_tasks"])/5,(own_plan["expires"]-v["tick"])/34 if own_plan else 0,
             bool(own_plan and own_plan["partner_reported"]),own_plan is not None and own_plan["initiator"]==v["id"],
             n["storage"][1]/12 if n.get("storage") else 0.,bool(n.get("storage"))],dtype=np.float32)


WIDTH=len(ACTIONS)+len(KINDS)+len(GOALS)+2*len(CAPS)+38


class ValueMind(MacroMind):
    def __init__(self,schedule,model=None,fallback=None,record=False):
        super().__init__(schedule,fallback,record)
        self.value_model=model
        self.capture=False
        self.forced_index=None
        self.options_now=[]
        self.features_now=None
        self.decision=None
        self.base_count=0

    def make_options(self,v,goals):
        self.known_shelter=self.known_home()
        movements=[]
        self.local_warning={tuple(a+b for a,b in zip(self.position,d)) for d in v.get("wall_warning",())}
        options=[Option(Choice("independent"),point=goals[0].target)]
        for j,m in enumerate(self.pending_messages):
            if m.task:
                options.append(Option(Choice(m.kind,m.task,m.cell,m.recipient,j),m.root,
                                      self.route_point(m.cell)))
        for task in v["local_tasks"]:
            if task["status"]!="committed":
                continue
            i=v["id"]
            peer=task["partner"] if i==task["initiator"] else task["initiator"]
            target=task["target"]
            donor=task["kind"]=="food" and i==task["partner"]
            helper=task["kind"]=="escort" and i==task["partner"]
            using_food=task["kind"]=="food" and not donor
            visible=next((cell for j,cell,_ in v["team"] if j==peer),None)
            if helper or donor:
                if visible is not None:
                    target=tuple(a+b for a,b in zip(v["anchor"],visible))
            if using_food and v["needs"] and v["needs"]["starved"]:
                target=v["anchor"]
            point=self.route_point(target)
            if not self.valid_execution(v,task,point,donor,helper):
                continue
            route=self.routes[point].route
            dest=Goal("team",point,route,self.route_costs[point],self.routes[point].risk,
                      self.routes[point].stale)
            index=len(goals)+len(movements)
            options.append(Option(Choice("continue",task["kind"],target,peer),task["id"],point,index))
            movements.append(dest)
        return options,movements

    def route_point(self,target):
        if target is None:
            return None
        point=relative(target,self.origin)
        if point in self.routes:
            return point
        frontiers=[p for p in self.routes if p!=self.position and
                   any(q not in self.cells for q in self.neighbors(p))]
        return min(frontiers,key=lambda p:(manhattan(p,point)+.4*self.route_costs[p],p),default=None)

    def valid_execution(self,v,task,point,donor,helper):
        if point is None or v["climbing"] or v["threats"] or v["stagger"]:
            return False
        plan=self.routes[point]
        if plan.arrival>task["expires"] or self.local_warning.intersection(plan.route):
            return False
        n=v["needs"]
        if n and plan.route and (n["activity"]!="awake" or n["starved"] or n["exhausted"]):
            return False
        kind=task["kind"]
        if (v["held"] or v["unlocked"]) and kind in ("rendezvous","expedition","resource"):
            return False
        if kind=="escort" and v["unlocked"] and task["partner_reported"]:
            return False
        if donor and n and not n["ration"]:
            return False
        if helper and task["partner_reported"]:
            return False
        return True

    def prepare_goals(self,v,goals,risk):
        goals=Mind56.prepare_goals(self,v,goals,risk)
        self.base_count=len(goals)
        self.options_now,moves=self.make_options(v,goals)
        return [*goals,*moves]

    def goal_distribution(self,model,rows,state,extra):
        return super().goal_distribution(model,rows[:self.base_count],state,extra)

    def candidate_features(self,v,option,independent):
        return option_features(self,v,option,independent)

    def reference_index(self,v):
        return None

    def select_goal(self,v,goals,logits,rng,sample):
        weights=getattr(self.value_model,"weights",WEIGHTS)
        baseline=super(MacroMind,self).select_goal(v,goals[:self.base_count],logits,rng,sample)
        independent=goals[baseline]
        self.options_now[0]=replace(self.options_now[0],point=independent.target)
        options=self.options_now
        result=0
        values=None
        if self.capture or self.value_model is not None and len(options)>1:
            matrix=np.stack([self.candidate_features(v,o,independent) for o in options])
            self.features_now=matrix
        if self.forced_index is not None:
            result=self.forced_index
        elif self.value_model is not None and len(options)>1:
            values=self.value_model.values(matrix)
            scores=values@weights
            result=int(scores.argmax())
            if scores[result]<self.value_model.margin:
                result=0
        elif not self.capture and (reference:=self.reference_index(v)) is not None:
            result=reference
        elif self.scorer is not None and not self.capture:
            old=self.scorer.choose(v,self.pending_messages)
            result=next((i for i,o in enumerate(options) if (o.choice.action,o.choice.task,o.choice.peer,o.choice.speak)==
                         (old.action,old.task,old.peer,old.speak)),0)
        picked=options[result]
        self.macro=picked.choice
        self.selected_task=picked.task_id
        self.selected_goal_index=picked.goal_index
        if self.diagnostics:
            considered=[i for i in range(1,len(options)) if i!=result]
            alt=max(considered,key=lambda i:float(values[i]@weights)) if values is not None and considered else None
            self.decision=dict(action=self.macro.action,task=self.macro.task,peer=self.macro.peer,
                               baseline=independent.kind,
                               value=[float(x) for x in values[result]] if values is not None else None,
                               alternative=dict(action=options[alt].choice.action,
                                                task=options[alt].choice.task,
                                                value=[float(x) for x in values[alt]]) if alt is not None else None)
        return picked.goal_index if picked.goal_index is not None else baseline

    def decision_observed(self,v,goals,goal,move,boost,tool,message,entry,goal_logits,option_logits,sample):
        # The frozen strategic head did not score a macro-owned route.
        if self.selected_goal_index is not None:
            goal_logits=None
        super().decision_observed(v,goals,goal,move,boost,tool,message,entry,goal_logits,option_logits,sample)

    def decide(self,v,messages,tools,*args,**kwargs):
        self.pending_messages=messages
        ordinary=[m for m in messages if m.task is None]
        action,entry,belief=Mind56.decide(self,v,ordinary,tools,*args,**kwargs)
        if self.macro.speak is not None:
            action=replace(action,speak=self.macro.speak)
        if self.macro.action=="continue" and not v["threats"] and self.last_intervention!=v["tick"]:
            plan=next((p for p in v["local_tasks"] if p["id"]==self.selected_task),None)
            requested=None
            if plan and self.macro.task=="resource":
                requested=("pack",None)
            if plan and self.macro.task=="food" and v["id"]==plan["partner"]:
                requested=("give_food",plan["initiator"])
            if requested in tools and tools[action.tool][0] not in ("eat_store","eat_ration","wake"):
                action=replace(action,tool=tools.index(requested),move=0,boost=0)
        return action,entry,belief
