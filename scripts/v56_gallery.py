"""Verify same-prefix and full-match Tactical Arena replays."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from maze.v4_match import save
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v55 import actor_for
from maze.v55_match import rules_for
from maze.v56 import ROOT, match
from maze.v56_encounters import ForkSession


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recording(name,data):
    path=ROOT/"recordings"/(name+".json")
    save(path,data)
    verify52(read(path))


def event(data,name):
    return next((e for e in data["events"] if e["kind"]==name),None)


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics",type=Path,default=ROOT/"metrics/final-paired.json")
    args=p.parse_args()
    actor=actor_for()
    witnesses=read(ROOT/"metrics/encounters.json")["rows"]
    chosen=max(witnesses,key=lambda r:(r["results"]["c2"]["alive20"]-r["results"]["c0"]["alive20"],
                                        r["results"]["c2"]["resumed"]>0,
                                        r["results"]["c0"]["hits"]-r["results"]["c2"]["hits"],
                                        r["results"]["c2"]["discovered"]))
    seed,i,tick=chosen["seed"],chosen["runner"],chosen["tick"]
    rules=rules_for("b0")
    output={}
    forks={}
    for mode,name in (("c0","encounter-original"),("c2","encounter-tactical")):
        s=ForkSession(rules,seed,mode,tick)
        row,data=match(mode,seed,actor,rules=rules,session=s,record=True)
        data["survival_instinct"]["switch_tick"]=tick
        data["survival_instinct"]["focus_runner"]=i
        recording(name,data)
        forks[mode]=data
    assert [f["state"] for f in forks["c0"]["frames"][:tick]]==[f["state"] for f in forks["c2"]["frames"][:tick]]
    intervention=next((k+1 for k,f in enumerate(forks["c2"]["frames"]) if f["survival_instinct"][i] and
                       f["survival_instinct"][i]["tactical"]),None)
    resume=next((k+1 for k,f in enumerate(forks["c2"]["frames"]) if f["survival_instinct"][i] and
                 f["survival_instinct"][i]["resumed"]),None)
    output["encounter"]=dict(case=chosen,intervention=intervention,resume=resume)
    groups=read(args.metrics)["groups"]
    c0={r["seed"]:r for r in groups["17/strong-night/c0"]["rows"]}
    c2=groups["17/strong-night/c2"]["rows"]
    seed=max(c2,key=lambda r:(r["success"]-c0[r["seed"]]["success"],r["escaped"]-c0[r["seed"]]["escaped"],
                               r["survived"]-c0[r["seed"]]["survived"]))["seed"]
    output["matched"]={}
    for mode in ("c0","c2"):
        r,data=match(mode,seed,actor,record=True)
        name="survival-"+mode+"-matched"
        recording(name,data)
        output["matched"][mode]=dict(seed=seed,alive=r["survived"],escaped=r["escaped"],ticks=r["ticks"])
    rows=sorted(c2,key=lambda r:(r["returns_before_dusk"],r["survived"]),reverse=True)
    seed=rows[0]["seed"]
    r,data=match("c2",seed,actor,record=True)
    e=event(data,"return_before_dusk")
    if e:
        recording("timed-return",data)
        output["return"]=dict(seed=seed,tick=e["tick"]+1,runner=e["runner"],survivors=r["survived"])
    multi=max((r for r in c2 if r["ticks"]>=rules.ticks*2),key=lambda r:(r["survived"],r["escaped"]),default=None)
    if multi:
        seed=multi["seed"]
        row,data=match("c2",seed,actor,record=True)
        recording("multi-day-journey",data)
        output["multi-day"]=dict(seed=seed,survived=row["survived"],escaped=row["escaped"],ticks=row["ticks"],
                                 location=rules.ticks*2)
    c3=groups["17/strong-night/c3"]["rows"]
    for row in sorted(c3,key=lambda r:(r["prepared"]>0,r["ration_eaten"],r["survived"]),reverse=True)[:4]:
        seed=row["seed"]
        _,data=match("c3",seed,actor,record=True)
        packed=event(data,"pack")
        if packed:
            recording("expedition-ration",data)
            output["ration"]=dict(seed=seed,tick=packed["tick"]+1,runner=packed["runner"],
                                  eaten=next((e["tick"]+1 for e in data["events"] if e["kind"]=="eat"
                                        and e["source"]=="eat_ration" and e["runner"]==packed["runner"]),None))
            break
    save(ROOT/"metrics/replay-gallery.json",output)
    print(output,flush=True)


if __name__=="__main__":
    main()
