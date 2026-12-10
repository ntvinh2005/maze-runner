"""Check retention, compute paired intervals, and verify recorded worlds."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from maze.v4_match import save
from maze.v521 import CASES, RecoveryTrial, recovery_config
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v53_cases import guardian_fixture
from maze.v5_world import Action
from maze.v55 import actor_for
from maze.v56 import Mind56, ROOT, Schedule


def retention():
    actor=actor_for()
    results={}
    for mode in ("c1","c2","c3"):
        attempts={}
        for case in CASES:
            outcomes=[]
            for seed in range(5_720_000,5_720_008):
                trial=RecoveryTrial(case,seed,recovery_config("rebalanced"),actor)
                schedule=Schedule.from_rules(trial.rules)
                trial.session.minds=[Mind56(mode,schedule) for _ in trial.session.minds]
                outcomes.append(trial.run()["success"])
            attempts[case]=sum(outcomes)
        guard=[]
        for seed in range(5_842_000,5_842_100):
            item=guardian_fixture(seed)
            if item is None:
                continue
            w,i,peer=item
            tools=w.tools(i)
            action,*_=Mind56(mode,Schedule.from_rules(w.rules)).decide(w.local[i],w.dialogue.offers(w,i),
                            tools,[],actor,None,np.random.default_rng(seed))
            comparison={}
            for candidate in ("as_chosen","without_hold"):
                fork=deepcopy(w)
                batch=[Action() for _ in w.positions]
                if candidate=="as_chosen" and tools[action.tool][0]=="hold":
                    batch[i]=Action(tool=action.tool)
                fork.step5(batch)
                comparison[candidate]=fork.health[peer]<w.health[peer]
            guard.append(comparison["without_hold"] and not comparison["as_chosen"])
            if len(guard)==32:
                break
        results[mode]=dict(recovery=attempts,guardian=sum(guard),guardian_n=len(guard))
    save(ROOT/"metrics/retention.json",results)
    print(results,flush=True)


def interval():
    source=json.loads((ROOT/"metrics/final-paired.json").read_text(encoding="utf-8"))["groups"]
    rng=np.random.default_rng(56)
    results={}
    for other in ("c1","c2","c3"):
        a={r["seed"]:r for r in source["17/strong-night/c0"]["rows"]}
        b=source[f"17/strong-night/{other}"]["rows"]
        indices=rng.integers(len(b),size=(5000,len(b)))
        measures={}
        for name in ("success","survived","escaped","key_delivery","first_sunset"):
            values=np.asarray([float(r[name])-float(a[r["seed"]][name]) for r in b])
            low,high=np.quantile(values[indices].mean(1),[.025,.975])
            measures[name]=dict(delta=float(values.mean()),low=float(low),high=float(high),
                                better=int(np.sum(values>0)),worse=int(np.sum(values<0)))
        results[other]=measures
    save(ROOT/"metrics/paired-confidence.json",results)
    print({k:v["success"] for k,v in results.items()},flush=True)


def recordings():
    paths=[p for v in ("v52","v521","v53","v54","v55","v56")
           for p in (Path("artifacts")/v/"recordings").glob("*.json")]
    paths.extend((ROOT/"verification").glob("browser-*.json"))
    for path in paths:
        assert verify52(json.loads(path.read_text(encoding="utf-8")))
    print("Verified",len(paths),"recordings")


if __name__=="__main__":
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("retention","interval","recordings"))
    globals()[p.parse_args().task]()
