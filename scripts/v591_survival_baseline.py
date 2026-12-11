"""Reproduce the frozen failure analysis from published manifests and replays."""
from collections import Counter
from pathlib import Path
import json

from maze.v591_overnight import ROOT
from maze.v591_panel import ARMS, atomic_json
from maze.v591_survival import path_digest
from maze.v4_world import manhattan

ARCHIVE=Path("artifacts/v591/continuation")
REPLAY=Path("artifacts/v591/recordings/dev-31-light-rations-250k.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def death_windows(replay):
    states={frame["state"]["tick"]:frame for frame in replay["frames"]}
    result=[]
    for e in replay["events"]:
        if e["kind"]!="eliminated":
            continue
        i,t=e["runner"],e["tick"]
        attacks=[r for r in replay["events"] if r["kind"]=="hit" and r["runner"]==i and r["tick"]<=t]
        first=min((r["tick"] for r in replay["events"] if r["kind"]=="detect" and
                   r["runner"]==i and r["tick"]<=t),default=None)
        window=[]
        for tick in range(max(1,t-12),t+1):
            frame=states.get(tick)
            if frame is None:
                continue
            s=frame["state"]
            row=dict(tick=tick,position=s["positions"][i],health=s["health"][i],satiety=s["satiety"][i],
                     stagger=s["stagger"][i],night=s["night"],ration=s["ration"][i],
                     danger=min((manhattan(s["positions"][i],c["pos"]) for c in s["creatures"]),default=None),
                     chosen_goal=frame["goals"][i],action=frame["actions"][i])
            window.append(row)
        result.append(dict(runner=i,tick=t,first_detection=first,first_attack=attacks[0]["tick"] if attacks else None,
                           attacks=attacks,observed_lethal_contacts=sum(a["tick"]>=t-12 for a in attacks),window=window))
    return result


def main():
    historical=read(ARCHIVE/"development-final.json")
    overview={}
    for arm,mode in (("c2","greedy"),("initial","sampled"),("100k","sampled"),("250k","sampled")):
        r=[v for v in historical["rows"] if v["arm"]==arm and v["mode"]==mode and v["preset"]=="light"]
        overview[arm]=dict(count=len(r),full=sum(v["all_escaped"] for v in r),
                           escape=sum(v["escaped"] for v in r),deaths=sum(5-v["survived"] for v in r),
                           delivery=sum(v["key_delivery"] for v in r),hit=sum(v["hit"] for v in r))
    assert [overview[a]["full"] for a in overview]==[0,0,0,0]
    manifest=read(ARCHIVE/"stage-b-final.json")["manifest"]
    arms=[r for block in manifest if block["ticks"]>100817 for r in block["runs"]]
    normal=[r for r in arms if not r["reset"]]
    light=[r for r in normal if r["preset"]=="light"]
    requests=[r for r in arms if r["requested_reset"]=="assistance"]
    tally=Counter(r["reset"] or "failed" for r in requests)
    replay=read(REPLAY)
    plan=[dict(tick=f["state"]["tick"],nettle=f["goals"][3],sable=f["goals"][4])
          for f in replay["frames"] if 138<=f["state"]["tick"]<=143]
    result=dict(checkpoints={label:path_digest(path) for label,path in ARMS.items()},
                matched_light=overview,normal_light=dict(n=len(light),deaths=sum(r["deaths"] for r in light),
                    full=sum(r["full"] for r in light)),reset_assistance=dict(tally),
                normal_opportunities={k:sum(r["counts"].get(k,0) for r in normal) for k in
                    ("legal-pack","legal-give_food","probability-pack","probability-give_food","issued-pack","issued-give_food")},
                normal_executed={k:sum(r["executed"].get(k,0) for r in normal) for k in ("pack","give_food")},
                replay=str(REPLAY),plan_alignment=plan,death_windows=death_windows(replay))
    atomic_json(ROOT/"baseline-audit-published.json",result)
    print(overview, result["normal_light"], result["reset_assistance"], result["normal_opportunities"], plan)


if __name__=="__main__":
    main()
