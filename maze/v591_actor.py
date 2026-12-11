"""Local factorized strategy and persistent commitments above C2 motion."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .strategic import Goal
from .v4_agents import translate
from .v4_world import manhattan
from .v52_agents import GWIDTH, OWIDTH, XWIDTH, Policy52
from .v5_world import Action
from .v56 import Mind56
from .v56_tactics import HungerEvasion, STATIONARY
from .v59_actor import PEER_WIDTH

SCHEMA=1
HEADS=("commitment","goal","speech","tool")
WIDTH=max(GWIDTH,OWIDTH)+20
CONTEXT=21+XWIDTH+8
COMMIT=("new","continue","suspend","terminate")
EXTRAS=("board","approach","board_read","board_write","TASK_PROPOSAL","TASK_ACCEPT",
        "TASK_REJECT","TASK_CANCEL","TASK_COMPLETE","ROUTE_UPDATE",*COMMIT)
BLOCK_MOVE=STATIONARY|{"board_read","board_write"}
TASK_LABELS=("expedition","escort","food","resource","rendezvous","evacuate")
ZERO_PEER=np.zeros(PEER_WIDTH,np.float32)


class FactorPolicy(nn.Module):
    """Transferred weights form the initial actor. No fallback action exists."""
    def __init__(self,reference=None):
        super().__init__()
        self.core=Policy52(transfer=False)
        if reference is not None:
            self.core.load_state_dict(reference.state_dict())
        self.peer=nn.Sequential(nn.Linear(PEER_WIDTH,12),nn.Tanh())
        self.commit_prior=nn.Parameter(torch.tensor([0.,1.4,-1.8,-1.8]))
        self.context=nn.Sequential(nn.Linear(CONTEXT+12,32),nn.Tanh())
        self.heads=nn.ModuleDict({kind:nn.Sequential(nn.Linear(WIDTH+44,32),nn.Tanh(),nn.Linear(32,1))
                                 for kind in HEADS})
        for head in self.heads.values():
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def score(self,kind,rows,context,partners,team,mask):
        p=self.peer(partners)*partners[...,0:1]
        t=self.peer(team)*team[...,0:1]
        combined=t.sum(-2)/team[...,0].sum(-1).clamp(min=1)[...,None]
        ctx=self.context(torch.cat((context,combined),-1)).unsqueeze(-2).expand(*rows.shape[:-1],32)
        delta=self.heads[kind](torch.cat((rows,p,ctx),-1)).squeeze(-1)
        state=context[...,:21]
        extra=context[...,21:21+XWIDTH]
        if kind=="goal":
            base,_=self.core.goals(rows[...,:GWIDTH],state,extra,mask)
        elif kind in ("speech","tool"):
            base=self.core.options(rows[...,:OWIDTH],state,extra,mask)
        else:
            first=WIDTH-20+EXTRAS.index("new")
            base=rows[...,first:first+len(COMMIT)]@self.commit_prior
        return (base+delta).masked_fill(~mask,-torch.inf)


@dataclass
class HeadSample:
    kind: str
    rows: np.ndarray
    context: np.ndarray
    partners: np.ndarray
    team: np.ndarray
    chosen: int
    logp: float
    temperature: float


def distribution(policy,kind,rows,context,partners,team,temperature=1.):
    tensors=[torch.from_numpy(value) for value in (rows,context,partners,team)]
    with torch.inference_mode():
        scores=policy.score(kind,*tensors,torch.ones(len(rows),dtype=torch.bool))
        return (scores/temperature).log_softmax(-1).numpy()


class Mind591(Mind56):
    def __init__(self,schedule,*,record=False,interval=4,temperature=.55,experiment=None):
        super().__init__("c2",schedule,"b2",record)
        self.interval=interval
        self.temperature=temperature
        self.commitment=None
        self.review_at=0
        self.board_location=None
        self.option_counts=Counter()
        self.detail=None
        self.audit_tools=False
        self.tool_logp=None
        self.tool_exploration_until=0
        self.experiment=experiment or {}
        self.review_signal=None
        self.goal_tasks={}
        self.selected_task_id=None

    def evasion(self,v):
        if self.experiment.get("tactics")=="hunger":
            return HungerEvasion(self.nav,v,self.observed,self.last_goal.target)
        return super().evasion(v)

    def commitment_key(self,j,goal):
        result=(goal.kind,goal.target,self.goal_partners.get(j))
        task=self.goal_tasks.get(j)
        return (*result,task["id"]) if task else result

    def make_goal(self,kind,point):
        plan=self.routes[point]
        return Goal(kind,point,plan.route,self.route_costs[point],plan.risk,plan.stale)

    def candidate_goals(self,v,risk):
        base=self.resource_goals(v,risk,self.goals5(v,risk))
        if v["held"]:
            base=[g for g in base if g.kind!="key"]
        base=[g for g in base if g.kind!="sleep"]
        if v["needs"] and not (v["health"]<v["max_health"] and self.nav.home(self.position)):
            base=[g for g in base if g.kind!="rest"]
        self.goal_partners={}
        self.goal_tasks={}
        if v.get("glade_board"):
            self.board_location=translate(self.position,v["glade_board"][0])
        if self.board_location in self.routes:
            base.append(self.make_goal("board",self.board_location))
        contacts={j:translate(self.position,delta) for j,delta,_ in v["team"]}
        for task in v.get("local_tasks",()):
            own=v["id"]
            peer=task["partner"] if task["initiator"]==own else task["initiator"]
            if task["status"]=="committed" and peer not in contacts:
                contacts[peer]=tuple(a-b for a,b in zip(task["target"],self.origin))
        for peer,point in contacts.items():
            if point in self.routes and point!=self.position:
                self.goal_partners[len(base)]=peer
                base.append(self.make_goal("approach",point))
        if self.experiment.get("commitments"):
            for task in v.get("local_tasks",()):
                if task["status"]!="committed" or task["kind"] not in TASK_LABELS:
                    continue
                point=tuple(a-b for a,b in zip(task["target"],self.origin))
                if point not in self.routes or self.routes[point].arrival>=task["expires"]:
                    continue
                peer=task["partner"] if task["initiator"]==v["id"] else task["initiator"]
                self.goal_partners[len(base)]=peer
                self.goal_tasks[len(base)]=task
                base.append(self.make_goal("task",point))
        base.append(self.make_goal("wait",self.position))
        if self.commitment is not None:
            old_kind,old_point,_=self.commitment[:3]
            exists=any(self.commitment_key(j,g)==self.commitment for j,g in enumerate(base))
            if not exists and old_kind in ("frontier","glade") and old_point in self.routes and old_point!=self.position:
                if old_kind=="glade" or any(q not in self.cells for q in self.neighbors(old_point)):
                    base.append(self.make_goal(old_kind,old_point))
        return base

    def actor_context(self,v,state,extra):
        extra=extra.copy()
        # Canonical values. This actor never uses the compatibility Energy slot.
        extra[-7]=0.
        extra[-5]=0.
        n=v["needs"] or {}
        _,unread,entries,facts=v.get("glade_board",(None,0,0,0))
        extended=np.asarray([v["left"]/self.schedule.cycle,v["remaining"]/self.schedule.horizon,
                             v.get("severe_hunger",False),unread/24,entries/24,facts/16,
                             n.get("satiety",100)/100,float(self.commitment is not None)],np.float32)
        return np.concatenate((state,extra,extended)).astype(np.float32,copy=False)

    def menus(self,v,goals,speech,tools,goal,context):
        ordinary=[j for j,m in enumerate(speech) if m.task is None]
        raw=super().encode52([speech[j] for j in ordinary],tools,v,goal)
        voices=np.zeros((len(speech),WIDTH),np.float32)
        voices[ordinary,:OWIDTH]=raw[:len(ordinary)]
        items=np.zeros((len(tools),WIDTH),np.float32)
        items[:,:OWIDTH]=raw[len(ordinary):]
        # The wake feature in the historical encoder depends on Energy.
        items[:,OWIDTH-3]=0.
        for j,m in enumerate(speech):
            if m.kind in EXTRAS:
                voices[j,WIDTH-20+EXTRAS.index(m.kind)]=1
            if m.task in TASK_LABELS:
                voices[j,-6]=1+TASK_LABELS.index(m.task)
            if m.cell is not None:
                voices[j,-5]=manhattan(m.cell,v["anchor"])/self.schedule.size
            voices[j,-4]=float(m.recipient is not None)
            voices[j,-3]=float(m.relay)
            voices[j,-2]=min(1.,max(0,v["tick"]-m.observed)/40) if m.observed is not None else 0.
        for j,(kind,target) in enumerate(tools):
            if kind in EXTRAS:
                items[j,WIDTH-20+EXTRAS.index(kind)]=1
            if kind=="board_write" and isinstance(target,str):
                items[j,-5]=float(target.startswith(("KEY","EXIT")))
            items[j,-4]=float(kind in BLOCK_MOVE)
            items[j,-3]=float(kind=="none")
        return voices,items

    def choose(self,policy,name,rows,context,peers,team,rng,sample,temperature=None):
        if len(rows)==1:
            return 0
        temperature=self.temperature if temperature is None else temperature
        lp=distribution(policy,name,rows,context,peers,team,temperature)
        if self.audit_tools and name=="tool":
            self.tool_logp=lp
        if sample:
            p=np.exp(lp)
            selected=int(rng.choice(len(p),p=p/p.sum()))
        else:
            selected=int(lp.argmax())
        self.trace591.append(HeadSample(name,rows,context,peers,team,selected,float(lp[selected]),temperature))
        return selected

    def decide(self,v,messages,tools,ids,model,detector,rng,*,sample=False,**kwargs):
        self.ingest(v)
        risk=self.planning(v)
        if v["warning"]:
            risk[self.position]=max(.11,risk.get(self.position,0))
        self.context=(v["night"],)
        goals=self.candidate_goals(v,risk)
        raw,state,extra=self.features52(v,goals,risk)
        context=self.actor_context(v,state,extra)
        teammate=dict(self.peer_observations)
        team=np.asarray(list(teammate.values()),np.float32)
        self.trace591=[]
        self.tool_logp=None
        self.option_logits=None
        tick=v["tick"]
        available=next((j for j,g in enumerate(goals)
                        if self.commitment_key(j,g)==self.commitment),None)
        danger=bool(v["threats"])
        early=False
        if self.experiment.get("review"):
            signal=(danger,v["health"],bool(v.get("severe_hunger")),not v["night"] and v["left"]<=5)
            if self.review_signal is not None:
                early=any(now and not old for now,old in zip((signal[0],*signal[2:]),
                                                            (self.review_signal[0],*self.review_signal[2:])))
                early|=signal[1]<self.review_signal[1]
            self.review_signal=signal
            self.option_counts["early-review"]+=early and available is not None and tick<self.review_at
        if available is not None and tick<self.review_at and (goals[available].route or available in self.goal_tasks) and not early:
            chosen=available
            commitment="continue"
        else:
            labels=COMMIT if available is not None and self.interval>1 else ("new",)
            rows=np.zeros((len(labels),WIDTH),np.float32)
            for j,k in enumerate(labels):
                rows[j,WIDTH-20+EXTRAS.index(k)]=1
                rows[j,-4]=float(danger)
                rows[j,-3]=len(goals[available].route)/self.schedule.size if available is not None else 0.
            which=self.choose(model,"commitment",rows,context,np.zeros((len(rows),PEER_WIDTH),np.float32),team,rng,sample)
            commitment=labels[which]
            if commitment=="new":
                rows=np.zeros((len(goals),WIDTH),np.float32)
                rows[:,:GWIDTH]=raw
                for j,g in enumerate(goals):
                    if g.kind in EXTRAS:
                        rows[j,WIDTH-20+EXTRAS.index(g.kind)]=1
                    trip=self.routes[g.target]
                    rows[j,-6:]=[(trip.arrival-tick)/self.schedule.size,trip.steps/self.schedule.size,
                                  trip.risk,trip.stale/self.schedule.size,float(g.kind=="wait"),
                                  self.schedule.hunger_tick*(trip.arrival-tick)/100+
                                  self.schedule.hunger_step*trip.steps/100]
                    if j in self.goal_tasks:
                        task=self.goal_tasks[j]
                        rows[j,-3]=(task["expires"]-trip.arrival)/self.schedule.cycle
                        rows[j,-2]=-(1+TASK_LABELS.index(task["kind"]))/len(TASK_LABELS)
                peers=np.asarray([teammate.get(self.goal_partners.get(j),ZERO_PEER) for j in range(len(goals))],np.float32)
                chosen=self.choose(model,"goal",rows,context,peers,team,rng,sample)
                g=goals[chosen]
                self.commitment=self.commitment_key(chosen,g)
            elif commitment=="continue":
                chosen=available
            else:
                chosen=next(j for j,g in enumerate(goals) if g.kind=="wait")
                if commitment=="terminate":
                    self.commitment=None
            self.review_at=tick+(2 if commitment=="suspend" else self.interval)
        goal=goals[chosen]
        selected_task=self.goal_tasks.get(chosen)
        self.selected_task_id=selected_task["id"] if selected_task else None
        self.last_goal=goal
        self.goal_label=goal.kind.replace("_"," ").capitalize()
        voices,items=self.menus(v,goals,messages,tools,goal,context)
        if self.experiment.get("commitments"):
            trip=self.routes[goal.target]
            duration=trip.arrival-tick
            hunger=self.schedule.hunger_tick*duration+self.schedule.hunger_step*trip.steps
            arrival=(v["needs"] or {}).get("satiety",100.)-hunger
            voices[:,-1]=float(chosen in self.goal_tasks)
            items[:,-6]=duration/self.schedule.size
            items[:,-2]=arrival/100
            items[:,-1]=float(chosen in self.goal_tasks)
        # Speech and tool are separate conditional heads. Neither edits the commitment.
        speech_peers=np.asarray([teammate.get(m.recipient,ZERO_PEER) for m in messages],np.float32)
        tool_peers=np.asarray([teammate.get(target,ZERO_PEER) if kind in ("give_food","offer","accept",
                                 "offer_key","accept_key","request_key","refuse_key") else ZERO_PEER
                               for kind,target in tools],np.float32)
        said=self.choose(model,"speech",voices,context,speech_peers,team,rng,sample)
        probe=sample and tick<self.tool_exploration_until and any(k in ("pack","give_food") for k,_ in tools)
        used=self.choose(model,"tool",items,context,tool_peers,team,rng,sample,
                         self.experiment.get("probe_temperature",1.25) if probe else None)
        self.option_counts["widened-tool-decisions"]+=bool(probe)
        aim=translate(goal.target,self.origin)
        action=self.execute(v,tools,Action(tool=used,speak=said,aim=aim))
        if tools[action.tool][0] in BLOCK_MOVE:
            action=Action(tool=action.tool,speak=action.speak,aim=action.aim,vote=action.vote)
        self.option_counts.update((commitment,"goal-"+goal.kind,"speech-"+messages[said].kind,
                                   "tool-"+tools[used][0]))
        self.option_counts["heads_sampled" if sample else "heads_greedy"]+=len(self.trace591)
        self.option_counts["tactical_override"]+=self.last_intervention==tick
        self.option_counts["tool_override"]+=used!=action.tool
        if self.audit_tools:
            for kind in ("pack","give_food","eat_ration","board_read","board_write"):
                candidates=[j for j,t in enumerate(tools) if t[0]==kind]
                if candidates:
                    self.option_counts["legal-"+kind]+=1
                    if self.tool_logp is not None:
                        self.option_counts["probability-"+kind]+=float(np.exp(self.tool_logp[candidates]).sum())
                    self.option_counts["issued-"+kind]+=tools[action.tool][0]==kind
            if chosen in self.goal_partners:
                self.option_counts["partner-"+str(self.goal_partners[chosen])]+=1
            if chosen in self.goal_tasks and commitment not in ("suspend","terminate"):
                self.option_counts["task-goal-ticks"]+=1
                self.option_counts["task-goal-movement"]+=bool(action.move)
        if self.diagnostics:
            self.detail=dict(tick=tick,goal=goal.kind,target=aim,partner=self.goal_partners.get(chosen),
                             speech=messages[said].kind,speech_to=messages[said].recipient,
                             interaction=tools[used][0],executed_tool=tools[action.tool][0],
                             commitment=commitment,active=self.commitment,review_at=self.review_at,
                             task_id=self.goal_tasks[chosen]["id"] if chosen in self.goal_tasks else None,
                             tactical_override=self.last_intervention==tick,mode="sampled" if sample else "greedy",
                             heads={h.kind:dict(index=h.chosen,legal=len(h.rows),logp=h.logp) for h in self.trace591})
        self.previous=goal.kind
        return action,None,None
