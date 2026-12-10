"""Run and inspect cooperative planning and expanded Administrator matches."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from .v4_match import ADMINS, save
from .v52_match import Session52, play, verify52
from .v53 import init_worker
from .v55 import actor_for
from .v55_match import EvacuationMind
from .v56 import Mind56
from .v56_navigation import Schedule
from .v57_agents import BoundedScorer, MacroMind, MacroScorer, candidates
from .v57_world import make_world, setup57

ROOT=Path("artifacts/v57")
TEAM=ROOT/"macro.json"
ADMIN=ROOT/"ranker.json"
RUNNERS={"macro57":"V5.7 · Learned macro decisions with C2 execution",
         "bounded57":"V5.7 · Learned macro decisions with safety and commitment limits",
         "control57":"V5.7 · Frozen A0 with C2, no macro policy"}
ADMIN_NAMES={"geometry57":"Geometry · expanded legal menu",
             "timed57":"Timed route ranker · expanded legal menu",
             "historical57":"V5.3 transferred · expanded legal menu",
             "ranking57":"V5.7 learned ranker · experimental"}


class ScriptedMacro:
    def choose(self,v,messages):
        options=candidates(v,messages)
        priority={"continue":5,"TASK_ACCEPT":4,"TASK_COMPLETE":3,"TASK_PROPOSAL":2,"independent":1}
        return max(options,key=lambda c:(priority.get(c.action,0),c.task=="resource"))


class Session57(Session52):
    def __init__(self,rules,seed,scorer=None,record=False,world=None):
        super().__init__(rules,seed,world if world is not None else make_world(rules,seed))
        schedule=Schedule.from_rules(rules)
        self.minds=[EvacuationMind("b2") if i==self.world.saboteur else
                    MacroMind(schedule,scorer,record) if scorer is not None and rules.team_tasks else
                    Mind56("c2",schedule,"b2",record)
                    for i in range(rules.population)]
        self.frames=[]
        self.record=record
        self.reroutes=0
        self.route_changes=[]
        self.guard_counterfactuals=[]
        self.guard_benefits=[]

    def actions(self,*args,**kwargs):
        w=self.world
        shifted=[e["closed"] for e in reversed(w.events) if e["tick"]==w.tick and e["kind"]=="shift"]
        tracked=[]
        if shifted:
            for i,mind in enumerate(self.minds):
                goal=mind.last_goal
                if w.active(i) and goal is not None:
                    blocked=next((c for c in shifted if tuple(x-y for x,y in zip(c,mind.origin)) in goal.route
                                  and tuple(x-y for x,y in zip(c,w.positions[i])) in w.local[i]["tiles"]),None)
                    if blocked is not None:
                        tracked.append((i,goal,blocked))
        result=super().actions(*args,**kwargs)
        self.route_changes=[]
        for i,old,blocked in tracked:
            mind=self.minds[i]
            new=mind.last_goal
            if new is not None and tuple(x-y for x,y in zip(blocked,mind.origin)) not in new.route:
                def absolute(cell):
                    return tuple(x+y for x,y in zip(cell,mind.origin))
                def route(goal):
                    return [w.positions[i],*[absolute(p) for p in goal.route[:24]]]
                self.route_changes.append(dict(runner=i,blocked=blocked,old_goal=old.kind,new_goal=new.kind,
                                               old_target=absolute(old.target),new_target=absolute(new.target),
                                               old_route=route(old),new_route=route(new)))
        self.reroutes+=len(self.route_changes)
        self.guard_counterfactuals=[]
        if self.record:
            actions,_=result
            for i,action in enumerate(actions):
                if w.active(i) and w.tools(i)[action.tool][0]=="hold":
                    fork=deepcopy(w)
                    counter=list(actions)
                    counter[i]=replace(action,tool=0)
                    fork.step5(counter)
                    self.guard_counterfactuals.append((i,fork.health))
        return result

    def offers(self,w,i):
        if isinstance(self.minds[i],MacroMind) or not w.rules.team_tasks:
            return super().offers(w,i)
        return w.dialogue.base_offers(w,i)

    def observe(self,actions,events):
        if self.record:
            minds=[]
            for i,mind in enumerate(self.minds):
                choice=getattr(mind,"macro",None)
                plans=self.world.dialogue.view_tasks(i,self.world.tick) if self.world.rules.team_tasks else ()
                minds.append(dict(action=choice.action if choice else None,
                                  task=choice.task if choice else None,plans=plans)
                             if self.world.active(i) else None)
            saved=[]
            for guardian,other in self.guard_counterfactuals:
                saved.extend(dict(tick=self.world.tick,guardian=guardian,runner=j,without_hold=hp,with_hold=actual)
                             for j,(hp,actual) in enumerate(zip(other,self.world.health))
                             if j!=guardian and hp<actual)
            self.guard_benefits.extend(saved)
            self.frames.append(dict(runners=minds,pending=self.world.pending,reroutes=self.route_changes,
                                    guardian_benefit=saved))


def load_macro(path=TEAM):
    return MacroScorer(json.loads(path.read_text(encoding="utf-8"))["weights"])


def match(seed,rules,actor,*,runner="macro57",admin="static",warden="scripted",
          warden_model=None,warden_label=None,record=False,scorer=None,controller=None,
          session=None,runner_label=None,admin_label=None):
    from .v57_admin import controller_for
    labels={**RUNNERS,"scripted57":"V5.7 · Scripted macro control with C2 execution"}
    if scorer is None and runner!="control57":
        scorer=ScriptedMacro() if runner=="scripted57" else load_macro()
        if runner=="bounded57":
            scorer=BoundedScorer(scorer)
    if controller is None and rules.dynamic:
        controller=controller_for(admin)
    label=ADMIN_NAMES.get(admin,ADMINS.get(admin,admin))
    if rules.dynamic and admin in ("delay","transferred"):
        label=ADMIN_NAMES["timed57" if admin=="delay" else "historical57"]
    session=session if session is not None else Session57(rules,seed,scorer,record)
    started=perf_counter()
    row,data,_=play(rules,seed,"learned","static" if controller else admin,warden,
                    record=record,model=actor,session=session,warden_model=warden_model,
                    admin_decider=controller,admin_label=admin_label or label,warden_label=warden_label,
                    control_label=runner_label or labels[runner],observer=lambda s,a,e:s.observe(a,e))
    events=session.world.events
    task_events=[e for e in events if e["kind"]=="task_complete"]
    row=dict(row,plans=len({e["task_id"] for e in task_events}),
             completed=dict(Counter(e["task"] for e in task_events)),
             proposals=sum(e.get("type")=="TASK_PROPOSAL" and e["kind"]=="speech" for e in events),
             acceptance=sum(e.get("type")=="TASK_ACCEPT" and e["kind"]=="speech_delivered" for e in events),
             warnings=sum(e["kind"]=="shift_warning" for e in events),
             cancelled=sum(e["kind"]=="shift_cancelled" for e in events),
             packed=sum(e["kind"]=="pack" for e in events),
             food_transfers=sum(e["kind"]=="give_food" for e in events),
             joint_plans=sum(n==2 for n in Counter(e["task_id"] for e in task_events).values()),
             reroutes=session.reroutes,search=dict(session.world.admin_search),seconds=perf_counter()-started)
    if data:
        data["schema"]=57
        data["strategy"]={k:row[k] for k in ("plans","joint_plans","completed","proposals","acceptance",
                                               "warnings","cancelled","reroutes","packed")}
        data["strategy"]["guardian_benefits"]=session.guard_benefits
        for frame,details in zip(data["frames"],session.frames):
            frame["strategy"]=details
    return row,data


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--size",type=int,default=17)
    p.add_argument("--preset",default="farming")
    p.add_argument("--budget",type=int,choices=[3,6,8],default=6)
    p.add_argument("--legacy",action="store_true")
    p.add_argument("--mode",choices=["specialized","hidden"],default="specialized")
    p.add_argument("--warden",choices=["mimic","passive","random","scripted","learned"],default="scripted")
    p.add_argument("--runner",choices=[*RUNNERS,"scripted57"],default="macro57")
    p.add_argument("--admin",choices=[*ADMINS,*ADMIN_NAMES],default="static")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.legacy and args.admin in ADMIN_NAMES:
        p.error("The selected Administrator expects the expanded legal menu")
    rules=setup57(args.preset,args.size,3 if args.legacy else args.budget,not args.legacy,
                  mode=args.mode,access_keys=2 if args.mode=="hidden" else 1)
    row,data=match(args.seed,rules,actor_for(),runner=args.runner,admin=args.admin,warden=args.warden,record=True)
    save(args.out,data)
    assert verify52(json.loads(args.out.read_text(encoding="utf-8")))
    print(row,flush=True)


if __name__=="__main__":
    main()
