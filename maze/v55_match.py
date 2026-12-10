"""Matched intervention policies and per-inhabitant evacuation measurement."""
from dataclasses import asdict

import numpy as np

from .strategic import Goal
from .v4_agents import translate
from .v4_world import manhattan
from .v52_match import Session52, play, setup
from .v54_strategy import Mind54, critic_input
from .v55_world import EXIT_REPORTS, Rules55, make_world

MODES = ("b0","b1","b2","b3")
LABELS = {"b0":"B0 · Frozen A0, original rules",
          "b1":"B1 · A0 with goal commitment",
          "b2":"B2 · A0 with persistent exit information",
          "b3":"B3 · A0 with explicit evacuation",
          "b4":"B4 · Targeted backward curriculum"}


def rules_for(mode, preset="strong-night", size=17, mode_world="specialized", **changes):
    legacy = setup(size,preset,mode_world,economy="balanced",**changes)
    if mode in ("b0","b1"):
        return legacy
    values=asdict(legacy)
    if mode=="b3":
        values.update(explicit_unlock=True)
    return Rules55(**values,explicit_evacuation=mode=="b3")


class EvacuationMind(Mind54):
    def __init__(self, mode, frames=False):
        super().__init__("a0" if mode=="b0" else "a2",frames)
        self.exit_information = {}
        self.protocol = mode in ("b2","b3")
        self.measure = None
        self.diagnostics = frames
        self.held_exit_state = None

    def ingest(self,v):
        super().ingest(v)
        for delta,(wall,kind) in v["tiles"].items():
            cell=translate(self.position,delta)
            if wall:
                self.exit_information.pop(cell,None)
            elif kind=="exit":
                if self.protocol and any(p!=cell for p in self.exit_information):
                    self.exit_information.clear()
                self.exit_information[cell]=(-1,v["tick"],True)
        if self.protocol:
            for e in v["social"]:
                if e["type"] in EXIT_REPORTS and e["cell"] is not None:
                    cell=translate(self.position,e["cell"])
                    if cell not in self.exit_information and not (
                        cell in self.visible and self.cells[cell].wall):
                        self.exit_information[cell]=(e["origin"],e["observed"],False)

    def goals5(self,v,risk):
        goals=super().goals5(v,risk)
        if not self.protocol:
            return goals
        parents,costs=self.path_tree(risk,v)
        occupied={(g.kind,g.target) for g in goals}
        def add(kind,cell):
            if (kind,cell) not in occupied:
                route=self.path(cell,parents)
                goals.append(Goal(kind,cell,route,costs[cell],sum(risk.get(p,0) for p in route),0.))
                occupied.add((kind,cell))
        if v["unlocked"] or v["held"]:
            for cell in self.exit_information:
                if cell in parents:
                    add("exit",cell)
                else:
                    frontier=[p for p in parents if p!=self.position and
                              any(q not in self.cells for q in self.neighbors(p))]
                    if frontier:
                        p=min(frontier,key=lambda q:(manhattan(q,cell)+.45*costs[q]+
                                                      2.0*self.visits.get(q,0),q))
                        add("exit",p)
        for message in reversed(self.social):
            cell=message["cell"]
            if message["type"] in ("FOLLOW_REQUEST","WAIT_FOR_ME") and cell in parents and (
                    cell!=self.position and v["tick"]-message["received"]<=7):
                add("team",cell)
                break
        return goals

    def prepare_goals(self,v,goals,risk):
        previous=self.held_exit_state
        self.held_exit_state=tuple(self.exit_information)
        choices=super().prepare_goals(v,goals,risk)
        news=any(e["type"] in ("EXIT_UNLOCKED","FOLLOW_REQUEST","WAIT_FOR_ME") for e in v["social"])
        if self.protocol and self.keep is not None and (self.held_exit_state!=previous or news):
            self.keep=None
            self.reason="new-information"
        return choices

    def encode52(self,messages,tools,v,goal):
        # Both actions are physical uses of the door at the same cell.
        compatible=[("unlock_exit",target) if kind=="leave_maze" else (kind,target) for kind,target in tools]
        return super().encode52(messages,compatible,v,goal)

    def decision_observed(self,v,goals,goal,move,boost,tool,message,entry,goal_logits,option_logits,sample):
        super().decision_observed(v,goals,goal,move,boost,tool,message,entry,goal_logits,option_logits,sample)
        n=v["needs"] or {}
        known = self.exit_information or {p:(-1,c.seen,True) for p,c in self.cells.items() if c.feature=="exit"}
        if not self.protocol:
            known = {**known,**{p:(origin,t,False) for (origin,k),(p,t) in self.reports.items() if k=="exit"}}
        incoming=[(e["type"],e["id"],e.get("hops",0)) for e in v["social"] if e["type"] in EXIT_REPORTS]
        real_routes=any(g.kind=="exit" and g.target in known for g in goals)
        self.measure=dict(known=bool(known),direct=any(f[2] for f in known.values()),route=real_routes,
                          goal=goal.kind,tool=tool[0],message=message.kind,incoming=incoming,
                          satiety=n.get("satiety"),energy=n.get("energy"),ration=n.get("ration",0),
                          help=[e["runner"] for e in self.social if e["type"] in ("REQUEST_HELP","FOOD_REQUEST")],
                          starved=bool(n.get("starved")),exhausted=bool(n.get("exhausted")))


class Session55(Session52):
    def __init__(self,rules,seed,mode,*,record=False,learning=False):
        super().__init__(rules,seed,make_world(rules,seed) if isinstance(rules,Rules55) else None)
        self.minds=[EvacuationMind("b0" if i==self.world.saboteur else mode,record)
                    for i in range(rules.population)]
        self.record=record
        self.learning=learning
        self.central=[]
        self.samples=[]
        self.events=[]
        self.frames=[]
        self.tick_origin=self.world.tick
        self.first_knowledge=[None]*rules.population
        self.first_route=[None]*rules.population
        self.starved=[0]*rules.population
        self.exhausted=[0]*rules.population
        self.after_open_wait=[0]*rules.population
        self.unresolved_help={}
        self.knowledge_at_open=None
        self.alive_at_open=None
        self.last_meal_opportunities=0
        self.inventory_at_open=None

    def actions(self,*args,**kwargs):
        w=self.world
        active=[w.active(i) for i in range(w.rules.population)]
        if self.learning:
            self.central.append(critic_input(w))
        result=super().actions(*args,**kwargs)
        snapshot = []
        for i,m in enumerate(self.minds):
            measure=getattr(m,"measure",None) if active[i] else None
            if measure:
                if measure["known"] and self.first_knowledge[i] is None:
                    self.first_knowledge[i]=dict(tick=w.tick,evidence="direct" if measure["direct"] else "message")
                if measure["route"] and self.first_route[i] is None:
                    self.first_route[i]=w.tick
                self.starved[i]+=measure["starved"]
                self.exhausted[i]+=measure["exhausted"]
                self.after_open_wait[i]+=bool(w.opened and w.positions[i]==w.layout.exit and measure["tool"]!="leave_maze")
                if (measure["satiety"] is not None and measure["satiety"]<30 and
                        measure["tool"] not in ("eat_store","eat_ration")):
                    self.last_meal_opportunities+=any(k in ("eat_store","eat_ration") for k,_ in w.tools(i))
                if self.learning and m.sampled is not None:
                    self.samples.append((w.tick-self.tick_origin,i,m.sampled))
            snapshot.append(measure)
        if self.record:
            self.frames.append(snapshot)
        return result

    def observe(self,actions,events):
        w=self.world
        for e in events:
            if e["kind"]=="exit_unlocked":
                death_at_open=sum(q["kind"]=="eliminated" for q in w.events[:w.events.index(e)])
                self.alive_at_open=len(w.positions)-death_at_open
                self.knowledge_at_open=sum(x is not None for x in self.first_knowledge)
                self.inventory_at_open=dict(pantry=w.food,rations=sum(w.rations))
            if e["kind"]=="give_food":
                self.unresolved_help.pop(e["receiver"],None)
            if e["kind"]=="speech" and e["type"] in ("REQUEST_HELP","FOOD_REQUEST"):
                self.unresolved_help[e["runner"]]=e["tick"]
        if self.learning:
            self.events.append(events)


def funnel(session):
    w=session.world
    by_person=[dict(exit_knowledge=session.first_knowledge[i],route=session.first_route[i],
                    starvation_ticks=session.starved[i],exhaustion_ticks=session.exhausted[i],
                    waiting_at_exit=session.after_open_wait[i]) for i in range(w.rules.population)]
    unlock=None
    for e in w.events:
        k=e["kind"]
        if k=="exit_unlocked":
            unlock=e["tick"]
        if k in ("key_discovered","key_acquired","exit_discovered","escape","eliminated","exit_unlocked"):
            by_person[e["runner"]].setdefault(k,e["tick"])
    counts={"pre_unlock_deaths":0,"post_unlock_deaths":0}
    unlocked=False
    for e in w.events:
        if e["kind"]=="exit_unlocked":
            unlocked=True
        if e["kind"]=="eliminated":
            counts["post_unlock_deaths" if unlocked else "pre_unlock_deaths"]+=1
    deliveries=[e for e in w.events if e["kind"]=="speech_delivered" and e["type"] in EXIT_REPORTS]
    speech={e["id"]:e for e in w.events if e["kind"]=="speech"}
    escapes=[e["tick"] for e in w.events if e["kind"]=="escape"]
    return dict(runners=by_person,unlock=unlock,alive_at_unlock=session.alive_at_open,
                knowledge_at_unlock=session.knowledge_at_open,resources_at_unlock=session.inventory_at_open,
                exit_deliveries=len(deliveries),relayed_deliveries=sum(speech[e["id"]]["relay"] for e in deliveries),
                late_questions=sum(e["type"]=="REQUEST_INFORMATION" and unlock is not None and e["tick"]>unlock
                                   for e in speech.values()),
                custody_expired=sum(e["kind"]=="key_drop" and e.get("cause",e.get("reason"))=="custody expired"
                                    for e in w.events),missed_meals=session.last_meal_opportunities,
                first_escape=min(escapes,default=None),last_escape=max(escapes,default=None),
                unresolved_help=sorted(i for i,t in session.unresolved_help.items() if w.active(i) and w.tick-t<=12),
                remaining=max(0,w.rules.horizon-w.tick),
                time_left_at_unlock=w.rules.horizon-unlock if unlock is not None else None,**counts)


def run(mode,rules,seed,actor,*,session=None,record=False,learning=False,admin="static",warden="scripted",
        warden_model=None,warden_label=None,admin_decider=None,admin_label=None,deadline=None,policy_label=None,
        control=None,stop_tick=None):
    s=session or Session55(rules,seed,mode,record=record,learning=learning)
    row,replay,_=play(rules,seed,"learned",admin,warden,record=record,model=actor,session=s,
                      warden_model=warden_model,warden_label=warden_label,
                      admin_decider=admin_decider,admin_label=admin_label,
                      collect=learning,sample=learning,frugal_teacher=True,deadline=deadline,control=control,
                      control_label=policy_label or LABELS[mode],stop_tick=stop_tick,
                      observer=lambda session,actions,events:session.observe(actions,events))
    details=funnel(s)
    if replay:
        for frame,measurements in zip(replay["frames"],s.frames):
            frame["evacuation"]=measurements
        replay["evacuation"]={"mode":mode,"funnel":details}
    if learning:
        offset=s.tick_origin
        row=dict(row,ticks=row["ticks"]-offset)
        dataset=(row,s.events,np.asarray(s.central),s.samples,rules.population,
                 critic_input(s.world) if row.get("truncated") else None)
    else:
        dataset=None
    return dict(row,funnel=details),replay,dataset
