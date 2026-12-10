"""Small counterfactuals for Guardian protection and ration receipt."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from .v4_layout import neighbors
from .v4_match import save
from .v4_world import Creature
from .v521 import TEAM,RecoveryTrial,recovery_config
from .v52_agents import Mind52,load52
from .v52_match import Session52,setup
from .v5_world import Action
from .v53 import init_worker


def guardian_fixture(seed):
    rules=setup(17,"strong-night",economy="balanced",day_creatures=0)
    w=Session52(rules,seed).world
    guardian=w.capabilities.index("guardian")
    if not guardian:
        return None
    protected=0
    w.tick=rules.daylight
    for raw in np.argwhere(w.board):
        cell=tuple(map(int,raw))
        if w.home(cell):
            continue
        adjacent=[p for p in neighbors(cell) if w.edge(cell,p,creature=True)]
        if len(adjacent)>=2:
            break
    w.positions[guardian],w.positions[protected]=adjacent[:2]
    w.creatures=[Creature(0,cell,True)]
    w.local=w.scan()
    return w,guardian,protected


def guardian_trial(seed,model):
    fixture=guardian_fixture(seed)
    if fixture is None:
        return None
    world,guardian,protected=fixture
    proposals=world.dialogue.offers(world,guardian)
    tools=world.tools(guardian)
    learned,_,_=Mind52().decide(world.local[guardian],proposals,tools,[],model,None,np.random.default_rng(seed))
    outcomes={}
    for use_hold in (False,True):
        copy=deepcopy(world)
        actions=[Action() for _ in copy.positions]
        if use_hold:
            actions[guardian]=Action(tool=tools.index(("hold",0)))
        copy.step5(actions)
        outcomes["hold" if use_hold else "no_hold"]=dict(health=copy.health[protected],
                                                         hit=copy.health[protected]<world.health[protected])
    return dict(seed=seed,learned_tool=tools[learned.tool][0],**outcomes)


def compare(count,seed,model):
    guardians=[]
    for j in range(count*3):
        row=guardian_trial(seed+j,model)
        if row is not None:
            guardians.append(row)
        if len(guardians)==count:
            break
    ration=[]
    for j in range(count):
        s=seed+j
        assisted=RecoveryTrial("assisted",s,recovery_config("rebalanced"),model).run()
        match=RecoveryTrial("assisted",s,recovery_config("rebalanced"),model)
        world=match.session.world
        while not world.done and world.tick<45:
            actions=match.actions(world)
            if world.tick==1:
                actions[match.donor]=Action()
            world.step5(actions)
        ration.append(dict(seed=s,assisted=assisted,no_food=match.score()))
    return dict(guardian=guardians,rations=ration,
                prevented_hits=sum(r["no_hold"]["hit"] and not r["hold"]["hit"] for r in guardians),
                learned_holds=sum(r["learned_tool"]=="hold" for r in guardians),
                success_with_food=sum(r["assisted"]["success"] for r in ration),
                success_without_food=sum(r["no_food"]["success"] for r in ration))


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner",type=Path,default=TEAM)
    parser.add_argument("--seed",type=int,default=5_836_600)
    parser.add_argument("--count",type=int,default=16)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=compare(args.count,args.seed,load52(args.runner))
    save(args.out,result)
    print({k:v for k,v in result.items() if not isinstance(v,list)})


if __name__=="__main__":
    main()
