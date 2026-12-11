"""Summarize normal-start and reset training separately from fixed evaluation."""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT=Path("artifacts/v591")
RUN=ROOT/"continuation"


def write_csv(path,rows):
    if not rows:
        return
    temp=path.with_suffix(".tmp")
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with temp.open("w",encoding="utf-8",newline="") as f:
        table=csv.DictWriter(f,fieldnames=fields)
        table.writeheader()
        table.writerows(rows)
    temp.replace(path)


def batches():
    stage_a=json.loads((ROOT/"actor.json").read_text(encoding="utf-8"))["manifest"]
    stage_b_path=RUN/"stage-b.json"
    stage_b=json.loads(stage_b_path.read_text(encoding="utf-8"))["manifest"] if stage_b_path.exists() else []
    cutoff=stage_a[-1]["ticks"]
    for batch in stage_a:
        yield "a",batch
    for batch in stage_b:
        if batch["ticks"]>cutoff:
            yield "b",batch


def main():
    cohorts=defaultdict(list)
    rolling=defaultdict(list)
    for stage,block in batches():
        milestone=(block["ticks"]-1)//10000*10000
        for r in block["runs"]:
            start="reset" if r["reset"] else "normal"
            cohorts[(stage,milestone,r["size"],r["preset"],start)].append(r)
            if r["terminated"]:
                rolling[(stage,block["ticks"],start)].append(r)
    rows=[]
    for (stage,milestone,size,preset,start),runs in sorted(cohorts.items()):
        done=[r for r in runs if r["terminated"]]
        def total(field):
            return sum(r.get(field,0) for r in runs)
        def count(kind):
            return sum(r.get("executed",{}).get(kind,0) for r in runs)
        rows.append(dict(stage=stage,checkpoint_tick_band=milestone,size=size,difficulty=preset,start=start,
                         rollouts=len(runs),complete_episodes=len(done),environment_ticks=total("ticks"),
                         preparation_ticks=total("prefix_ticks"),active_agent_ticks=total("decisions"),
                         full_escapes=sum(r["full"] for r in done),key_deliveries=sum(r["opened"] for r in done),
                         mean_team_reward=total("reward")/len(runs),coverage=sum(r.get("coverage",0) for r in
                         runs if "coverage" in r)/sum("coverage" in r for r in runs)
                         if any("coverage" in r for r in runs) else "",
                         legal_pack=sum(r["counts"].get("legal-pack",0) for r in runs),
                         legal_transfer=sum(r["counts"].get("legal-give_food",0) for r in runs),
                         packing_selections=sum(r["counts"].get("tool-pack",0) for r in runs),
                         transfer_selections=sum(r["counts"].get("tool-give_food",0) for r in runs),
                         completed_packs=count("pack") if any("executed" in r for r in runs) else "",
                         completed_transfers=count("give_food") if any("executed" in r for r in runs) else "",
                         board_reads=count("board_read") if any("executed" in r for r in runs) else "",
                         board_publishes=count("board_publish") if any("executed" in r for r in runs) else "",
                         recorded_recoveries=count("recovered") if any("executed" in r for r in runs) else "",
                         starvation_ticks=total("starvation_ticks") if any("starvation_ticks" in r for r in runs) else ""))
    write_csv(RUN/"training-by-cohort.csv",rows)
    write_csv(RUN/"training-by-batch.csv",[dict(stage=stage,ticks=tick,start=start,
              episodes=len(group),escapes=sum(r["full"] for r in group),
              key_deliveries=sum(r["opened"] for r in group))
              for (stage,tick,start),group in sorted(rolling.items())])
    dev_path=RUN/"dev-expanded.json"
    if dev_path.exists():
        dev=json.loads(dev_path.read_text(encoding="utf-8"))
        write_csv(RUN/"development-by-mode.csv",dev["summary"])


if __name__=="__main__":
    main()
