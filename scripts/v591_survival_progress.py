"""Generate resumable-run cohort curves and paired development summaries."""
import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from maze.v591_overnight import ROOT
from maze.v591_panel import atomic_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cohorts(root):
    rows=[]
    for label in ("aggregate","rich","selected","selected-main","selected-750000","selected-1000000"):
        path=root/(label+".json")
        if not path.is_file():
            continue
        state=read(path)
        source=state["origin"]["ticks"]
        groups=defaultdict(list)
        for batch in state["manifest"]:
            if batch["ticks"]>source:
                for run in batch["runs"]:
                    groups[(batch["ticks"]//10000*10000,run["size"],run["preset"],run["reset"] or "normal")].append(run)
        for (tick,size,preset,start),runs in sorted(groups.items()):
            total=Counter()
            actions=Counter()
            requests=Counter()
            for row in runs:
                total.update(row["executed"])
                actions.update(row["counts"])
                if row["requested_reset"]:
                    requests.update((row["requested_reset"]+"→"+(row["reset"] or "failed"),))
            done=[r for r in runs if r["terminated"]]
            rows.append(dict(arm=label,tick_band=tick,size=size,preset=preset,start=start,episodes=len(done),
                             ticks=sum(r["ticks"] for r in runs),prefix_ticks=sum(r["prefix_ticks"] for r in runs),
                             full=sum(r["full"] for r in done),deaths=sum(r["deaths"] for r in done),
                             escape=sum(r["escaped"] for r in done),delivery=sum(r["opened"] for r in done),
                             pack=total["pack"],food_transfers=total["give_food"],eligible_pack=actions["legal-pack"],
                             eligible_food_transfer=actions["legal-give_food"],
                             pack_probability=actions["probability-pack"],transfer_probability=actions["probability-give_food"],
                             actual_joint_tasks=sum(len(r["joint_tasks"]) for r in runs),requests=json.dumps(requests)))
    return rows


def paired(rows,left,right,mode):
    baseline={r["seed"]:r for r in rows if r["arm"]==left and r["mode"]==(mode if left!="c2" else "greedy")}
    pairs=defaultdict(list)
    for r in rows:
        if r["arm"]==right and r["mode"]==mode and r["seed"] in baseline:
            pairs[(r["size"],r["preset"])].append((baseline[r["seed"]],r))
    result=[]
    rng=np.random.default_rng(151591)
    for (size,preset),data in sorted(pairs.items()):
        delta=np.asarray([int(b["all_escaped"])-int(a["all_escaped"]) for a,b in data])
        interval=np.percentile(rng.choice(delta,(4000,len(delta)),replace=True).mean(1),[2.5,97.5])
        result.append(dict(size=size,preset=preset,pairs=len(data),mode=mode,delta=float(delta.mean()),
                           interval=interval.tolist(),gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                           extra_escapes=sum(b["escaped"]-a["escaped"] for a,b in data),
                           death_delta=sum(a["survived"]-b["survived"] for a,b in data)))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    args=p.parse_args()
    root=args.root
    rows=cohorts(root)
    if rows:
        output=root/"learning-curves.csv"
        temp=output.with_suffix(".tmp")
        with temp.open("w",encoding="utf-8",newline="") as f:
            out=csv.DictWriter(f,fieldnames=tuple(rows[0]))
            out.writeheader()
            out.writerows(rows)
        temp.replace(output)
    reference=root/"frozen-development.json"
    if reference.is_file():
        base=read(reference)["rows"]
        comparisons={}
        for arm,name in (("aggregate","aggregate-development"),("rich","rich-development"),
                         ("selected","selected-mid-development"),("target","selected-target-development")):
            path=root/(name+".json")
            if path.is_file():
                merged=base+read(path)["rows"]
                comparisons[arm]=[r for mode in ("sampled","greedy") for r in paired(merged,"250k",arm,mode)]
        final=root/"final-qualification.json"
        if final.is_file():
            for control in ("250k","c2"):
                comparisons["final-vs-"+control]=[r for mode in ("sampled","greedy")
                                                 for r in paired(read(final)["rows"],control,"candidate",mode)]
        atomic_json(root/"paired-development.json",comparisons)
    print(len(rows),"training cohorts")


if __name__=="__main__":
    main()
