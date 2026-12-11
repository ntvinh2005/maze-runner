"""Reachable cooperative training starts. Prefix choices earn no PPO reward."""
from copy import deepcopy
from functools import lru_cache
from time import perf_counter

from .v55 import actor_for
from .v56_navigation import Schedule
from .v57 import load_macro
from .v57_agents import BoundedScorer, MacroMind
from .v591 import Session591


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
