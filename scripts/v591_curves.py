"""Export learning curves and a table from recorded on-policy batches."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path("artifacts/v591")


def summary(path):
    log=json.loads(path.read_text(encoding="utf-8"))
    result=[]
    for batch in log["manifest"]:
        rows=batch["runs"]
        normal=[r for r in rows if r["terminated"] and not r["reset"]]
        reset=[r for r in rows if r["terminated"] and r["reset"]]
        result.append(dict(seed=log["config"]["seed"],ticks=batch["ticks"],updates=batch["updates"],
            seconds=batch["seconds"],normal=len(normal),normal_full=sum(r["full"] for r in normal),
            resets=len(reset),reset_full=sum(r["full"] for r in reset),
            mean_reward=sum(r["reward"] for r in rows)/len(rows),entropy=batch.get("entropy",0.)))
    return result


def main():
    all_runs=[summary(p) for p in (ROOT/"actor.json",ROOT/"replica.json") if p.exists()]
    rows=[r for run in all_runs for r in run]
    with (ROOT/"learning-curve.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,layout="constrained")
    for rr in all_runs:
        x=[r["ticks"] for r in rr]
        y=[r["normal_full"]/r["normal"] if r["normal"] else float("nan") for r in rr]
        axes[0].plot(x,y,marker=".",label=f"Seed {rr[0]['seed']}")
        axes[1].plot(x,[r["mean_reward"] for r in rr],marker=".")
    axes[0].set(ylabel="Full-escape rate per batch",ylim=(-.03,1.03),
                title="Stage A · on-policy, sampled training")
    axes[0].legend(frameon=False)
    axes[1].set(xlabel="Cumulative simulator ticks",ylabel="Mean team return per rollout")
    for ax in axes:
        ax.grid(alpha=.25)
    svg=ROOT/"learning-curve.svg"
    fig.savefig(svg,metadata={"Date":None})
    contents=svg.read_text(encoding="utf-8")
    svg.write_text("\n".join(line.rstrip() for line in contents.splitlines())+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
