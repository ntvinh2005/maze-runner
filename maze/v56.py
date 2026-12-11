"""Frozen-weight navigation, tactical survival, and expedition ablations."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .v4_agents import translate
from .v4_match import save
from .v52_match import verify52
from .v53 import init_worker
from .v55 import actor_for
from .v55_match import EvacuationMind, Session55, rules_for, run
from .v56_navigation import Schedule, TimedNavigation, estimate
from .v56_tactics import Evasion, HungerEvasion, Step, STATIONARY

ROOT=Path("artifacts/v56")
MODES=("c0","c1","c2","c3","static-threat")
LABELS={"c0":"C0 | Frozen A0 reference","c1":"C1 | Frozen A0 and timed navigation",
        "c2":"C2 | Frozen A0 and programmed evasion","c3":"C3 | Frozen A0, evasion and resource forecasts",
        "static-threat":"Ablation | Static creature forecasts"}
ACTOR=None
DEV=5_962_000
TEST=5_971_000


class Mind56(EvacuationMind):
    def __init__(self,mode,schedule,protocol="b0",record=False):
        super().__init__(protocol,record)
        self.variant=mode
        self.schedule=schedule
        self.last_map_tick=-1
        self.observed={}
        self.timeline=None
        self.resumes=0
        self.last_intervention=None

    def path_tree(self,risk,view):
        if self.last_map_tick!=view["tick"]:
            self.nav=TimedNavigation(self,view,self.schedule,risk)
            self.routes=self.nav.routes(self.position)
            self.route_costs={p:plan.score(view["tick"]) for p,plan in self.routes.items()}
            self.last_map_tick=view["tick"]
        return self.routes,self.route_costs

    def path(self,point,parents):
        return parents[point].route

    def prepare_goals(self,v,goals,risk):
        self.candidates_now=super().prepare_goals(v,goals,risk)
        return self.candidates_now

    def features52(self,v,goals,risk):
        rows,state,extra=super().features52(v,goals,risk)
        if self.variant!="c3":
            return rows,state,extra
        scale=17/self.schedule.size
        rows[:,6:10]*=scale
        state[1]*=64/max(64,self.schedule.daylight) if not v["night"] else 1.
        state[4]*=364/max(364,self.schedule.horizon)
        state[9]*=scale if state[9]>=0 else 1.
        state[10]*=64/max(64,self.schedule.daylight) if state[10]>=0 else 1.
        home=self.known_home()
        shelter=min((self.routes[p].arrival-v["tick"] for key,(p,_,_) in self.resources.items()
                     if isinstance(key,tuple) and key[0]=="bed" and p in self.routes),default=None)
        self.forecasts=[estimate(self.routes[g.target],home,v,self.nav,shelter) for g in goals]
        return rows,state,extra

    def known_home(self):
        return min((plan for p,plan in self.routes.items() if self.nav.home(p)),
                   key=lambda plan:plan.arrival,default=None)

    def goal_distribution(self,model,rows,state,extra):
        logits,value=super().goal_distribution(model,rows,state,extra)
        if self.variant!="c3" or not self.forecasts or self.forecasts[0]["energy"] is None:
            return logits,value
        adjustment=[]
        for goal,f in zip(self.candidates_now,self.forecasts):
            hunger=f["satiety"]+f["ration"]*30
            energy=f["energy"]
            stationary=not goal.route
            penalty=0. if stationary else min(1.3,max(0.,(14.-energy)/15,(18.-hunger)/20))
            if (f["home_ticks"] is not None and goal.kind=="frontier" and f["ticks"]>8 and
                    f["daylight_margin"] is not None and f["daylight_margin"]<0):
                penalty+=.14
            adjustment.append(-penalty)
        return logits+logits.new_tensor(adjustment),value

    def decision_observed(self,*args,**kwargs):
        super().decision_observed(*args,**kwargs)
        self.option_logits=args[9]

    def pack_proposal(self,v,tools,step,plan):
        if self.variant!="c3" or v["needs"] is None or self.option_logits is None:
            return step
        n=v["needs"]
        pack=next((i for i,(k,_) in enumerate(tools) if k=="pack"),None)
        if pack is None or n["satiety"]<22 or v["threats"] or tools[step.tool][0] in ("eat_store","eat_ration"):
            return step
        goal=self.last_goal
        if goal.kind not in ("frontier","key","exit"):
            return step
        forecast=max(2*(plan.arrival-v["tick"]),.5*(self.schedule.daylight+self.schedule.cycle))
        estimated=n["satiety"]-forecast*(self.schedule.hunger_tick+self.schedule.hunger_step)
        if estimated>=74 or v["left"]<8 or not goal.route:
            return step
        # Compatibility adapter to the historical interaction head. A ration is
        # only a candidate at the actual pantry and still competes with other tools.
        head=self.option_logits[-len(tools):].clone()
        head[pack]+=min(1.65,.8+(74-estimated)/32)
        chosen=int(head.argmax())
        return Step(tool=pack) if chosen==pack else step

    def decide(self,v,messages,tools,*args,**kwargs):
        self.option_logits=None
        action,entry,belief=super().decide(v,messages,tools,*args,**kwargs)
        return self.execute(v,tools,action),entry,belief

    def execute(self,v,tools,action):
        plan=self.routes[self.last_goal.target]
        step=Step(action.move,action.boost,action.tool)
        n=v["needs"]
        can_walk=not (v["climbing"] or n and (n["activity"]!="awake" or (n["starved"] and not v.get("slow_starvation")) or n["exhausted"]))
        # The parent maps geometric paths to actions. Respect the timed plan's
        # actual first substep, including intentional waits and climb duration.
        if can_walk and (tools[step.tool][0] not in STATIONARY or tools[step.tool][0]=="climb") and plan.first:
            kind,*choice=plan.first
            if kind=="walk":
                step=Step(*choice,0 if tools[step.tool][0]=="climb" else step.tool)
            elif kind=="wait":
                step=Step(tool=0 if tools[step.tool][0]=="climb" else step.tool)
            elif kind=="climb":
                target=translate(choice[0],self.origin)
                use=next((i for i,t in enumerate(tools) if t==("climb",target)),None)
                if use is not None:
                    step=Step(tool=use)
        for key,cell in v.get("creature_targets",{}).items():
            self.observed[key]=(translate(self.position,cell),v["tick"])
        self.observed={k:tag for k,tag in self.observed.items() if v["tick"]-tag[1]<=1}
        original=step
        step=self.pack_proposal(v,tools,step,plan)
        if step!=original:
            self.tick_stats["prepared"]+=1
        intervention=None
        if self.variant in ("c2","c3","static-threat") and self.observed and not self.nav.home(self.position):
            planner=self.evasion(v)
            try:
                step,intervention=planner.search(step,tools)
            finally:
                planner.paths.cache_clear()
        if intervention:
            self.tick_stats["evaded_override"]+=1
            if tools[step.tool][0]=="hold" and step.tool!=original.tool:
                self.tick_stats["tactical_hold"]+=1
            self.last_intervention=v["tick"]
        resumed=self.last_intervention is not None and intervention is None and not self.observed and bool(step.move)
        if resumed:
            self.resumes+=1
            self.last_intervention=None
        if self.measure is not None:
            self.measure["tool"]=tools[step.tool][0]
        if self.diagnostics:
            self.timeline=dict(planner=self.variant,goal=self.last_goal.kind,planned=original.move,
                               move=step.move,tool=tools[step.tool][0],resumed=resumed,tactical=intervention,
                               forecast=estimate(plan,self.known_home(),v,self.nav))
        return replace(action,move=step.move,boost=step.boost,tool=step.tool)

    def evasion(self,v):
        if getattr(self,"experimental_hunger_tactics",False):
            return HungerEvasion(self.nav,v,self.observed,self.last_goal.target)
        return Evasion(self.nav,v,self.observed,self.last_goal.target,forecast=self.variant!="static-threat")


class Session56(Session55):
    def __init__(self,rules,seed,mode,protocol="b0",record=False):
        super().__init__(rules,seed,protocol,record=record)
        if mode!="c0":
            schedule=Schedule.from_rules(rules)
            self.minds=[m if i==self.world.saboteur else Mind56(mode,schedule,protocol,record)
                        for i,m in enumerate(self.minds)]
        self.first_sunset=None
        self.first_death=None
        self.before_key=0
        self.death_total=0
        self.held_any=False
        self.exposure=Counter()
        self.tactical_frames=[]

    def actions(self,*args,**kwargs):
        w=self.world
        active=[w.active(i) for i in range(w.rules.population)]
        result=super().actions(*args,**kwargs)
        if self.record:
            self.tactical_frames.append([getattr(m,"timeline",None) if ok else None for m,ok in zip(self.minds,active)])
        self.exposure["outside_day" if not w.night else "outside_night"]+=sum(
            ok and not w.home(p) for ok,p in zip(active,w.positions))
        return result

    def observe(self,actions,events):
        super().observe(actions,events)
        for e in events:
            if e["kind"]=="eliminated":
                self.death_total+=1
                self.first_death=e["tick"] if self.first_death is None else self.first_death
                self.before_key+=not self.held_any
            elif e["kind"]=="key_acquired":
                self.held_any=True
            elif e["kind"]=="sunset" and self.first_sunset is None:
                self.first_sunset=self.world.rules.population-self.death_total


def match(mode,seed,actor,*,size=17,preset="strong-night",record=False,admin="static",warden="scripted",
          admin_decider=None,admin_label=None,warden_model=None,warden_label=None,protocol="b0",rules=None,session=None):
    settings=rules or rules_for(protocol,preset,size,training_modules=admin=="random" and size<=17)
    session=session or Session56(settings,seed,mode,protocol,record)
    started=perf_counter()
    row,replay,_=run(protocol,settings,seed,actor,session=session,record=record,admin=admin,
                     admin_decider=admin_decider,admin_label=admin_label,warden=warden,warden_model=warden_model,
                     warden_label=warden_label,policy_label=LABELS[mode])
    w=session.world
    stats=sum((m.tick_stats for m in session.minds),Counter())
    row.update(first_sunset=session.first_sunset if session.first_sunset is not None else row["survived"],
               first_death=session.first_death,before_key=session.before_key,outside=dict(session.exposure),
               prepared=sum(e["kind"]=="pack" for e in w.events),ration_eaten=sum(e["kind"]=="eat" and
               e["source"]=="eat_ration" for e in w.events),tactical=stats["evaded_override"],
               repositioned=sum(getattr(m,"resumes",0) for m in session.minds),
               holds_tactical=stats["tactical_hold"],ration_end=sum(w.rations),seconds=perf_counter()-started)
    if replay:
        for frame,tactical in zip(replay["frames"],session.tactical_frames):
            frame["survival_instinct"]=tactical
        replay["survival_instinct"]=dict(mode=mode,metrics=row)
    return row,replay


def worker(job):
    global ACTOR
    if ACTOR is None:
        ACTOR=actor_for()
    mode,seed,size,preset,admin=job
    return match(mode,seed,ACTOR,size=size,preset=preset,admin=admin)[0]


def summarize(rows):
    mean=lambda key:float(np.mean([r[key] for r in rows]))
    unlock=[r for r in rows if r["key_delivery"]]
    return dict(n=len(rows),wins=sum(r["success"] for r in rows),key=len(unlock),
                alive=mean("survived"),escaped=mean("escaped"),all_at_sunset=sum(r["first_sunset"]==5 for r in rows),
                deaths_before_key=sum(r["before_key"] for r in rows),deaths=sum(5-r["survived"] for r in rows),
                deaths_before_unlock=sum(r["funnel"]["pre_unlock_deaths"] for r in rows),
                all_at_unlock=sum(r["funnel"]["alive_at_unlock"]==5 for r in unlock),
                first_death=float(np.mean([r["first_death"] for r in rows if r["first_death"] is not None]))
                if any(r["first_death"] is not None for r in rows) else None,
                returns=mean("returns_before_dusk"),hungry=mean("hungry_ticks"),exhausted=mean("exhausted_ticks"),
                food_assistance=sum(r["food_transfers"] for r in rows),
                ration_packed=sum(r["prepared"] for r in rows),rations_eaten=sum(r["ration_eaten"] for r in rows),
                tactical=sum(r["tactical"] for r in rows),resumed=sum(r["repositioned"] for r in rows),
                seconds_per_game=mean("seconds"),ticks=sum(r["ticks"] for r in rows))


def compare(args):
    start=perf_counter()
    groups={}
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for size in args.sizes:
            for preset in args.presets:
                for mode in args.modes:
                    admin="random" if preset=="dynamic" else "static"
                    stage="integrated" if preset=="dynamic" else preset
                    jobs=[(mode,s,size,stage,admin) for s in range(args.seed,args.seed+args.count)]
                    rows=list(pool.map(worker,jobs))
                    groups[f"{size}/{preset}/{mode}"]=dict(summary=summarize(rows),rows=rows)
                    save(args.out,dict(groups=groups,seconds=perf_counter()-start))
                    print(size,preset,mode,groups[f"{size}/{preset}/{mode}"]["summary"],flush=True)


def replay(args):
    _,data=match(args.mode,args.seed,actor_for(),size=args.size,preset=args.preset,record=True,protocol=args.protocol)
    save(args.out,data)
    assert verify52(json.loads(args.out.read_text(encoding="utf-8")))


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(required=True)
    c=sub.add_parser("compare")
    c.add_argument("--seed",type=int,default=TEST)
    c.add_argument("--count",type=int,default=64)
    c.add_argument("--workers",type=int,default=4)
    c.add_argument("--sizes",type=int,nargs="+",default=[17])
    c.add_argument("--presets",nargs="+",default=["strong-night"])
    c.add_argument("--modes",nargs="+",choices=MODES,default=MODES[:4])
    c.set_defaults(fn=compare)
    r=sub.add_parser("replay")
    r.add_argument("mode",choices=MODES)
    r.add_argument("--seed",type=int,required=True)
    r.add_argument("--size",type=int,default=17)
    r.add_argument("--preset",default="strong-night")
    r.add_argument("--protocol",choices=("b0","b2","b3"),default="b0")
    r.set_defaults(fn=replay)
    for cmd in (c,r):
        cmd.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.fn(args)


if __name__=="__main__":
    main()
