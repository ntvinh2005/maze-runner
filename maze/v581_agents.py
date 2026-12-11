"""Personal skills and exact local contracts above C2 navigation."""
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from .strategic import Goal
from .v4_world import manhattan
from .v57_agents import Choice
from .v58_agents import Option, PlanValue, ValueMind, WIDTH, relative

PERSONAL=("pack","eat_store","eat_ration","rest","return_home","shorten")
SKILLS=("prepare","escort","food","coordination")
FEATURES=("tool:pack","tool:eat_store","tool:eat_ration","tool:rest","tool:return_home","tool:shorten",
          "skill:prepare","skill:escort","skill:food","skill:coordination","independent",
          "baseline_eta","target_eta","baseline_energy_after_leg","baseline_satiety_after_leg",
          "target_energy_after_leg","target_satiety_after_leg","baseline_return_known",
          "baseline_return_feasible","stock_freshness","clock_until_planned_expiry")
INPUTS=WIDTH+len(FEATURES)
UTILITY=np.asarray([1.,1.,.40,.30,1.],np.float32)
ARMS={"e3":{"prepare"},"e4":{"escort"},"e5":{"food"},"e6":set(SKILLS),"e7":set(SKILLS)}


def family(choice):
    if choice.action=="independent":
        return "independent"
    if choice.task=="personal":
        return "prepare"
    return choice.task if choice.task in ("escort","food") else "coordination"


def exact(choice,task_id):
    return choice.action,choice.task,choice.cell,choice.peer,task_id


class SkillValue(PlanValue):
    weights=UTILITY

    def __init__(self):
        nn.Module.__init__(self)
        self.margin=.04
        self.layers=nn.Sequential(nn.Linear(INPUTS,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,5))


def model_from(data):
    if data["schema"]!=581 or data["inputs"]!=INPUTS:
        raise ValueError("Incompatible strategic skill checkpoint")
    model=SkillValue()
    model.load_state_dict({name:torch.tensor(x) for name,x in data["model"].items()})
    model.margin=float(data["margin"])
    if not 0<=model.margin<=.5:
        raise ValueError("Invalid strategic skill threshold")
    return model.eval()


def absolute(point,origin):
    return tuple(a+b for a,b in zip(point,origin))


class SkillMind(ValueMind):
    def __init__(self,schedule,families,model=None,fallback=None,record=False):
        super().__init__(schedule,model,fallback,record)
        self.families=set(families)
        self.continuation=None
        self.skill_possibilities=None
        self.legacy_execution=False
        self.skill_reference=False

    def make_options(self,v,goals):
        options,movements=super().make_options(v,goals)
        if self.legacy_execution:
            return options,movements
        options=[o for o in options if family(o.choice) in self.families or o.choice.action=="independent"]
        n=v["needs"]
        if not n or v["climbing"] or v["threats"] or v["stagger"]:
            return options,movements
        local=[]
        pantry=self.resources.get("store")
        here=self.position
        if "prepare" in self.families:
            if pantry and pantry[1]>0 and v["tick"]-pantry[2]<=16 and pantry[0] in self.routes:
                if not n["ration"]:
                    local.append(("pack",pantry[0],"personal"))
                if n["satiety"]<91:
                    local.append(("eat_store",pantry[0],"personal"))
            if n["activity"]=="awake" and n["energy"]<86:
                local.append(("rest",here,"personal"))
            if not self.nav.home(here) and self.known_shelter and self.known_shelter.route:
                local.append(("return_home",self.known_shelter.route[-1],"personal"))
            nearby=[g for g in goals if g.kind=="frontier" and self.routes[g.target].arrival-v["tick"]<=6]
            if nearby:
                local.append(("shorten",nearby[0].target,"personal"))
        if n["ration"] and n["satiety"]<94 and ("prepare" in self.families or "food" in self.families):
            gifted=bool(n.get("received_ration")) and "food" in self.families
            local.append(("eat_ration",here,"food" if gifted or "prepare" not in self.families else "personal"))
        for tool,point,kind in local:
            route=self.routes[point]
            if route.route and (n["activity"]!="awake" or n["exhausted"] or n["starved"]):
                continue
            action=(tool if kind=="personal" else "eat_ration")
            option=Option(Choice(action,kind,absolute(point,self.origin)),point=point,
                          goal_index=len(goals)+len(movements))
            options.append(option)
            movements.append(Goal("team",point,route.route,self.route_costs[point],route.risk,route.stale))
        return options,movements

    def valid_execution(self,v,task,point,donor,helper):
        if not super().valid_execution(v,task,point,donor,helper):
            return False
        if task["kind"]!="escort" or self.legacy_execution:
            return True
        if v["unlocked"]:
            return False
        if task["initiator"]==v["id"]:
            return bool(v["held"])
        sight=next((held for j,_,held in v["team"] if j==task["initiator"]),None)
        return sight is not False

    def candidate_features(self,v,option,independent):
        base=super().candidate_features(v,option,independent)
        n=v["needs"] or {}
        a=self.routes.get(independent.target)
        b=self.routes.get(option.point)
        kind=family(option.choice)
        def forecast(route):
            if route is None:
                return 0.,0.,0.
            eta=route.arrival-v["tick"]
            return (eta/64,(n.get("energy",100)-eta*self.schedule.energy_tick
                            -route.steps*self.schedule.energy_step)/100,
                    (n.get("satiety",100)-eta*self.schedule.hunger_tick
                     -route.steps*self.schedule.hunger_step)/100)
        pantry=self.resources.get("store")
        contract=next((p for p in v["local_tasks"] if p["id"]==option.task_id),None)
        independent_eta,independent_energy,independent_satiety=forecast(a)
        eta,energy,satiety=forecast(b)
        from .v56_navigation import estimate
        fb=estimate(a,self.known_shelter,v,self.nav) if a is not None else {}
        extra=[*(option.choice.action==tool for tool in PERSONAL),
               *(kind==name for name in (*SKILLS,"independent")),independent_eta,eta,
               independent_energy,independent_satiety,energy,satiety,fb.get("home_ticks") is not None,
               fb.get("return_feasible") is True,1.-min(1.,(v["tick"]-pantry[2])/32) if pantry else 0.,
               (contract["expires"]-v["tick"])/34 if contract else 0.]
        return np.concatenate((base,np.asarray(extra,np.float32)))

    def reference_index(self,v):
        if self.skill_reference:
            from .v581_bank import reference
            return reference(self,v)
        return None

    def select_goal(self,v,goals,logits,rng,sample):
        original=self.forced_index
        if self.continuation:
            signature=self.continuation
            self.forced_index=next((j for j,o in enumerate(self.options_now)
                                    if exact(o.choice,o.task_id)==signature),None)
        goal=super().select_goal(v,goals,logits,rng,sample)
        self.forced_index=original
        self.skill_possibilities=self.options_now
        if self.diagnostics and self.decision is not None:
            option=next((o for o in self.options_now if o.choice is self.macro),None)
            target=self.macro.cell
            self.decision.update(skill=family(self.macro),target=target,task_id=self.selected_task,
                                 eta=self.routes[option.point].arrival-v["tick"]
                                 if option and option.point in self.routes else None,
                                 daylight_left=None if v["night"] else v["left"],held=v["held"],
                                 phase_ticks_left=v["left"],execution="C2 and legal physical tools")
        return goal

    def decide(self,v,messages,tools,*args,**kwargs):
        action,entry,belief=super().decide(v,messages,tools,*args,**kwargs)
        tool=self.macro.action
        if (tool in PERSONAL and not v["threats"] and self.last_intervention!=v["tick"] and
                self.macro.cell==v["anchor"] and (tool,None) in tools):
            action=replace(action,tool=tools.index((tool,None)),move=0,boost=0)
        return action,entry,belief
