"""Reachable cooperative training starts. Prefix choices earn no PPO reward."""
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from time import perf_counter

from .v55 import actor_for
from .v56_navigation import Schedule
from .v57 import load_macro
from .v57_agents import BoundedScorer, MacroMind
from .v591 import Session591
from .v4_world import manhattan


@lru_cache(maxsize=1)
def reference_actor():
    return actor_for()


@lru_cache(maxsize=1)
def reference_macro():
    return BoundedScorer(load_macro())


def opportunities(world):
    """Reset-selection information is private to the trainer."""
    active=[i for i in world.loyal if world.active(i)]
    tools={i:world.tools(i) for i in active}
    pack=any(("pack",None) in tools[i] for i in active)
    assist=any(kind=="give_food" and world.satiety[peer]<50 and
               (world.positions[peer]!=world.store or not world.food)
               for i in active for kind,peer in tools[i])
    carrying=any(world.rations[i] for i in active)
    committed=any(t["kind"] in ("resource","food","escort","expedition") and t["status"]=="committed"
                  for i in active for t in world.local[i].get("local_tasks",()))
    return dict(pantry=pack,assistance=assist,carrying=carrying,commitment=committed)


def reach_opportunity(rules,seed,deadline,target):
    parent=Session591(rules,seed,"born-c2")
    if target!="pantry":
        navigation=Schedule.from_rules(rules)
        parent.minds=[MacroMind(navigation,reference_macro()) for _ in parent.minds]
    world=parent.world
    nearby=None
    horizon=min(rules.ticks*2+40,350) if target=="assistance" else min(rules.ticks+36,215)
    for _ in range(horizon):
        if world.done or (deadline is not None and perf_counter()>=deadline):
            break
        if world.tick>=5:
            available=opportunities(world)
            if available[target]:
                return parent,world.tick,target
            if nearby is None and available["carrying"]:
                nearby=deepcopy(parent)
        actions,_=parent.actions(reference_actor(),None,"learned","scripted",None,"none")
        world.step5(actions)
    # A real carried ration is a smaller affordance than an eligible recipient.
    # Keep the labels distinct and let the learner decide every tail action.
    return nearby,world.tick,"carrying" if nearby is not None else None


def survival_prefix(rules,seed,deadline,target):
    """Bounded legal reference prefix. No forced tail actions or fallback label."""
    parent=Session591(rules,seed,"born-c2")
    if target in ("assistance","commitment"):
        navigation=Schedule.from_rules(rules)
        parent.minds=[MacroMind(navigation,reference_macro()) for _ in parent.minds]
    w=parent.world
    prepared=set()
    horizon=min(rules.ticks+36,190) if target=="assistance" else min(rules.daylight+24,145)
    for _ in range(horizon):
        if w.done or (deadline is not None and perf_counter()>=deadline):
            break
        active=[i for i in w.loyal if w.active(i)]
        tools={i:w.tools(i) for i in active}
        if target=="assistance":
            reached=any(kind=="give_food" and w.satiety[peer]<58. and not w.rations[peer]
                        and peer in tools and ("eat_store",None) not in tools[peer]
                        for i in active for kind,peer in tools[i])
        elif target=="threat":
            reached=any(kind=="hold" and any(j!=i and manhattan(w.positions[i],w.positions[j])<=3
                        and creature in w.local[j].get("creature_targets",{})
                        for j in active) for i in active for kind,creature in tools[i])
        elif target=="pantry":
            reached=w.tick>=7 and any(("pack",None) in tools[i] and w.satiety[i]>30 for i in active)
        elif target=="commitment":
            reached=any(t["status"]=="committed" and tuple(t["target"])!=w.positions[i]
                        and t["expires"]-w.tick>=5
                        for i in active for t in w.local[i].get("local_tasks",()))
        else:
            reached=w.opened or any(w.has_key(i) for i in active)
        if reached:
            return parent,w.tick,target,len(prepared)
        actions,_=parent.actions(reference_actor(),None,"learned","scripted",None,"none")
        if target=="assistance":
            # A labeled legal reference action makes carrying trajectories
            # available without modifying the inventory or the learner's tail.
            for i in active:
                if i not in prepared and ("pack",None) in tools[i] and w.satiety[i]>=68:
                    actions[i]=replace(actions[i],tool=tools[i].index(("pack",None)),move=0,boost=0)
                    prepared.add(i)
        w.step5(actions)
    return None,w.tick,None,len(prepared)
