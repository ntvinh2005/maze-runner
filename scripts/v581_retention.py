"""Run the historical recovery and Guardian fixtures through the integrated skill actor."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v4_match import save
from maze.v521 import CASES, RecoveryTrial, recovery_config
from maze.v53 import init_worker
from maze.v53_cases import guardian_fixture
from maze.v5_world import Action
from maze.v58_learning import actor
from maze.v56_navigation import Schedule
from maze.v581 import ROOT, checkpoint
from maze.v581_agents import ARMS, SkillMind


class FixtureMind(SkillMind):
    def decide(self,v,*args,**kwargs):
        local=dict(v,id=-1,local_tasks=(),known_capabilities={},wall_warning=())
        return super().decide(local,*args,**kwargs)


def main():
    init_worker()
    policy=actor()
    model=checkpoint("e6")
    recovery={}
    for case in CASES:
        wins=0
        for seed in range(5720000,5720008):
            trial=RecoveryTrial(case,seed,recovery_config("rebalanced"),policy)
            schedule=Schedule.from_rules(trial.rules)
            trial.session.minds=[FixtureMind(schedule,ARMS["e6"],model) for _ in trial.session.minds]
            wins+=trial.run()["success"]
        recovery[case]=wins
    saved=0
    n=0
    for seed in range(5842000,5842100):
        item=guardian_fixture(seed)
        if item is None:
            continue
        w,i,peer=item
        tools=w.tools(i)
        choice,_,_=FixtureMind(Schedule.from_rules(w.rules),ARMS["e6"],model).decide(
            w.local[i],w.dialogue.offers(w,i),tools,[],policy,None,np.random.default_rng(seed))
        damage=[]
        for selected in (False,True):
            branch=deepcopy(w)
            actions=[Action() for _ in w.positions]
            if selected and tools[choice.tool][0]=="hold":
                actions[i]=Action(tool=choice.tool)
            branch.step5(actions)
            damage.append(branch.health[peer]<w.health[peer])
        saved+=damage[0] and not damage[1]
        n+=1
        if n==32:
            break
    results=dict(recovery=recovery,guardian=saved,guardian_n=n)
    save(ROOT/"retention-e6.json",results)
    print(results,flush=True)


if __name__=="__main__":
    main()
