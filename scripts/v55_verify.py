"""Retention fixtures, paired outcome intervals, and raw replay verification."""
import argparse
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
from maze.v55 import CHECKPOINT, ROOT, actor_for
from maze.v55_match import EvacuationMind
from copy import deepcopy


def retention():
    actor,mode=actor_for(CHECKPOINT)
    recovery={}
    for name in CASES:
        recovery[name]=0
        for seed in range(5_720_000,5_720_008):
            trial=RecoveryTrial(name,seed,recovery_config("rebalanced"),actor)
            trial.session.minds=[EvacuationMind(mode) for _ in trial.session.minds]
            recovery[name]+=trial.run()["success"]
    guardian=[]
    for seed in range(5_842_000,5_842_096):
        item=guardian_fixture(seed)
        if item is None:
            continue
        w,i,peer=item
        legal=w.tools(i)
        a,*_=EvacuationMind(mode).decide(w.local[i],w.dialogue.offers(w,i),legal,[],actor,None,
                                        np.random.default_rng(seed))
        worlds={}
        for label in ("actor","no-restraint"):
            clone=deepcopy(w)
            moves=[Action() for _ in w.positions]
            if label=="actor" and legal[a.tool][0]=="hold":
                moves[i]=Action(tool=a.tool)
            clone.step5(moves)
            worlds[label]=clone.health[peer]<w.health[peer]
        guardian.append(dict(seed=seed,picked=legal[a.tool][0],prevented=worlds["no-restraint"] and not worlds["actor"]))
        if len(guardian)==32:
            break
    return dict(recovery=recovery,guardian=guardian,prevented=sum(row["prevented"] for row in guardian))


def paired():
    def groups(name):
        return json.loads((ROOT/"metrics"/name).read_text(encoding="utf-8"))["groups"]
    rows=groups("full-controls.json")|groups("full-trained.json")
    rng=np.random.default_rng(55)
    result={}
    for anchor,variant in (("b0","b1"),("b1","b2"),("b2","b3"),("b2","b4"),("b0","b4")):
        x={r["seed"]:r for r in rows[anchor]["rows"]}
        sample=rows[variant]["rows"]
        indices=rng.integers(len(sample),size=(5000,len(sample)))
        result[f"{anchor}/{variant}"]={}
        for col in ("success","escaped","survived","key_delivery"):
            diff=np.array([float(p[col])-float(x[p["seed"]][col]) for p in sample])
            low,high=np.quantile(diff[indices].mean(1),[.025,.975])
            result[f"{anchor}/{variant}"][col]=dict(delta=float(diff.mean()),low=float(low),high=float(high),
                            improved=int(np.sum(diff>0)),worsened=int(np.sum(diff<0)))
    return result


def recordings():
    folders=[Path("artifacts")/v/"recordings" for v in ("v52","v521","v53","v54","v55")]
    paths=[path for folder in folders for path in sorted(folder.glob("*.json"))]
    generated=ROOT/"verification/browser-match.json"
    if generated.exists():
        paths.append(generated)
    for path in paths:
        verify52(json.loads(path.read_text(encoding="utf-8")))
    return len(paths)


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("retention","paired","replays"))
    args=parser.parse_args()
    if args.task=="replays":
        print("Deterministically verified",recordings(),"recordings",flush=True)
    else:
        task=retention if args.task=="retention" else paired
        value=task()
        save(ROOT/"metrics"/(args.task+".json"),value)
        print(value.get("recovery",{}),value.get("prevented",""),flush=True)


if __name__=="__main__":
    main()
