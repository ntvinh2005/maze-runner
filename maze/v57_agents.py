"""Small learned macro scorer over private, engine-validated opportunities."""
from dataclasses import dataclass, replace

import numpy as np

from .strategic import Goal
from .v56 import Mind56
from .v57_tasks import KINDS

ACTIONS=("independent","TASK_PROPOSAL","TASK_ACCEPT","TASK_REJECT","TASK_CANCEL",
         "TASK_COMPLETE","ROUTE_UPDATE","continue")
WIDTH=len(ACTIONS)+len(KINDS)+11+len(ACTIONS)*11


@dataclass(frozen=True)
class Choice:
    action: str
    task: str | None = None
    cell: tuple | None = None
    peer: int | None = None
    speak: int | None = None


def candidates(v,messages):
    choices=[Choice("independent")]
    choices.extend(Choice(m.kind,m.task,m.cell,m.recipient,j) for j,m in enumerate(messages) if m.task)
    for task in v["local_tasks"]:
        if task["status"]=="committed":
            choices.append(Choice("continue",task["kind"],task["target"],task["partner"]
                                  if task["initiator"]==v["id"] else task["initiator"]))
    return choices


def features(v,choice):
    n=v["needs"] or {}
    anchor=v["anchor"]
    distance=sum(abs(x-y) for x,y in zip(anchor,choice.cell)) if choice.cell is not None else 0
    peer=next((cell for j,cell,_ in v["team"] if j==choice.peer),None)
    action=np.asarray([choice.action==k for k in ACTIONS],dtype=np.float32)
    context=np.asarray([distance/8, (sum(map(abs,peer))/6 if peer is not None else 1.),
                        n.get("satiety",100)/100,n.get("energy",100)/100,n.get("ration",0),
                        v["health"]/v["max_health"],bool(v["threats"]),v["night"],v["held"],v["unlocked"],
                        min(v["left"],64)/64],dtype=np.float32)
    return np.concatenate((action,[choice.task==k for k in KINDS],context,
                           (action[:,None]*context).ravel())).astype(np.float32)


class MacroScorer:
    def __init__(self,weights):
        self.weights=np.asarray(weights,dtype=np.float32)
        if self.weights.shape!=(WIDTH,) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid macro checkpoint")

    def rank(self,v,options):
        scores=np.stack([features(v,c) for c in options])@self.weights
        return options[int(scores.argmax())]

    def choose(self,v,messages):
        return self.rank(v,candidates(v,messages))


class BoundedScorer:
    """Ablate when plans can divert a tactical episode. Keep the weights fixed."""
    def __init__(self,scorer):
        self.scorer=scorer

    def choose(self,v,messages):
        needs=v["needs"] or {}
        at_home=v["tiles"][(0,0)][1]=="glade"
        unsafe=bool(v["threats"]) or (not at_home and (v["night"] or v["left"]<16))
        critical=needs.get("energy",100)<25 or needs.get("satiety",100)<27
        recent=any(t["initiator"]==v["id"] and v["tick"]-t["created"]<22 for t in v["local_tasks"])
        options=[]
        for c in candidates(v,messages):
            if c.action in ("TASK_PROPOSAL","TASK_ACCEPT","continue"):
                if (unsafe or critical) and c.task!="food":
                    continue
                if (v["held"] or v["unlocked"]) and c.task in ("rendezvous","expedition","resource"):
                    continue
                if recent and c.action=="TASK_PROPOSAL":
                    continue
            options.append(c)
        return self.scorer.rank(v,options)


class MacroMind(Mind56):
    def __init__(self,schedule,scorer,record=False):
        super().__init__("c2",schedule,"b2",record)
        self.scorer=scorer
        self.macro=None
        self.forced=None
        self.macro_index=None

    def prepare_goals(self,v,goals,risk):
        goals=super().prepare_goals(v,goals,risk)
        self.macro_index=None
        if self.macro.action!="continue" or v["threats"] or v["climbing"]:
            return goals
        n=v["needs"]
        if n and (n["exhausted"] or n["starved"] or n["activity"]!="awake"):
            return goals
        target=self.macro.cell
        if self.macro.task in ("escort","food"):
            peer=next((delta for j,delta,_ in v["team"] if j==self.macro.peer),None)
            if peer is not None:
                target=tuple(x+y for x,y in zip(v["anchor"],peer))
        point=tuple(x-y for x,y in zip(target,self.origin))
        if point not in self.routes:
            # Approach a known frontier, never walk through geometry from a chat message.
            frontier=[p for p in self.routes if any(q not in self.cells for q in self.neighbors(p))]
            if not frontier:
                return goals
            point=min(frontier,key=lambda p:(sum(abs(x-y) for x,y in zip(p,point))+.4*self.route_costs[p],p))
        route=self.routes[point].route
        local_goal=Goal("team",point,route,self.route_costs[point],sum(risk.get(p,0) for p in route),0.)
        self.macro_index=len(goals)
        self.candidates_now=[*goals,local_goal]
        return self.candidates_now

    def select_goal(self,v,goals,logits,rng,sample):
        if self.macro_index is not None:
            return self.macro_index
        return super().select_goal(v,goals,logits,rng,sample)

    def decide(self,v,messages,tools,*args,**kwargs):
        choice=self.forced if self.forced is not None else self.scorer.choose(v,messages)
        self.macro=choice
        ordinary=[m for m in messages if m.task is None]
        action,entry,belief=super().decide(v,ordinary,tools,*args,**kwargs)
        if choice.speak is not None:
            action=replace(action,speak=choice.speak)
        if choice.action=="continue" and not v["threats"] and self.last_intervention!=v["tick"]:
            requested={"resource":("pack",None),"food":("give_food",choice.peer)}.get(choice.task)
            if requested in tools and tools[action.tool][0] not in ("eat_store","eat_ration","wake"):
                action=replace(action,tool=tools.index(requested),move=0,boost=0)
        return action,entry,belief
