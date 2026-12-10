"""Recreate the published V5.7 recordings through the real simulator."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v4_match import save
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v55 import actor_for
from maze.v57 import ROOT, match
from maze.v57_world import setup57


FIXED={
    "learned-cooperation": (5701103,"farming",17,"macro57","static",6,"specialized"),
    "scripted-meeting": (5701103,"farming",17,"scripted57","random",6,"specialized"),
    "large-maze-expedition": (5701116,"light",31,"macro57","random",8,"specialized"),
    "hidden-warden": (5701120,"farming",17,"macro57","random",6,"hidden"),
    "administrator-static": (5705010,"farming",17,"control57","static",6,"specialized"),
    "administrator-random": (5705010,"farming",17,"control57","random",6,"specialized"),
    "administrator-learned": (5705010,"farming",17,"control57","ranking57",6,"specialized"),
    "administrator-timed": (5705009,"farming",17,"control57","timed57",6,"specialized"),
}


def publish(name,row,replay):
    assert verify52(json.loads(json.dumps(replay)))
    save(ROOT/"recordings"/(name+".json"),replay)
    print(name,row["seed"],row["escaped"],row["survived"],replay["strategy"],flush=True)
    return dict(seed=row["seed"],ticks=row["ticks"],escaped=row["escaped"],survived=row["survived"],
                admin=replay["policies"]["admin"],runner=replay["policies"]["runner"],
                events={kind:[e["tick"] for e in replay["events"] if e["kind"]==kind][:12] for kind in
                        ("task_complete","hold","give_food","pack","shift_warning","shift","team_escape")},
                reroutes=[dict(tick=i+1,**e) for i,f in enumerate(replay["frames"])
                          for e in f["strategy"]["reroutes"]],
                protection=replay["strategy"]["guardian_benefits"])


def main():
    init_worker()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--name",nargs="+",choices=FIXED,default=list(FIXED))
    cli.add_argument("--survival",action="store_true")
    args=cli.parse_args()
    actor=actor_for()
    index=ROOT/"gallery.json"
    showcase=json.loads(index.read_text(encoding="utf-8")) if index.is_file() else {}
    for name in args.name:
        seed,preset,size,runner,admin,budget,mode=FIXED[name]
        rules=setup57(preset,size,budget,mode=mode,access_keys=2 if mode=="hidden" else 1)
        row,replay=match(seed,rules,actor,runner=runner,admin=admin,record=True)
        showcase[name]=publish(name,row,replay)
    if args.survival:
        panel=json.loads((ROOT/"team-bounded-fresh.json").read_text(encoding="utf-8"))["rows"]
        seed=next((r["seed"] for r in panel if r["job"][2]=="bounded57" and r["success"]),None)
        if seed is not None:
            for name,runner in (("survival-frozen","control57"),("survival-bounded","bounded57")):
                row,replay=match(seed,setup57("strong-night"),actor,runner=runner,record=True)
                showcase[name]=publish(name,row,replay)
        rules=setup57("strong-night")
        for seed in range(5704001,5704017):
            row,replay=match(seed,rules,actor,runner="control57",record=True)
            if replay["strategy"]["guardian_benefits"]:
                showcase["guardian-protection"]=publish("guardian-protection",row,replay)
                break
    save(index,showcase)


if __name__=="__main__":
    main()
