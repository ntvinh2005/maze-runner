"""Plot Strong-night validation for the two matched PPO training seeds."""
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter


def main():
    root = Path("artifacts/v54-training")
    target = Path("artifacts/v54/verification/learning-curves.png")
    target.parent.mkdir(parents=True,exist_ok=True)
    fig,axes = plt.subplots(1,3,figsize=(12,4),sharey=True,layout="constrained")
    fig.suptitle("Strong-night validation during V5.4 training",fontsize=15)
    names = ("A1  Feed-forward","A2  Goal commitment","A3  Recurrent commitment")
    for axis,variant,title in zip(axes,("a1","a2","a3"),names):
        for suffix,label,color in (("","Seed 19","#186f97"),("-seed37","Seed 37","#a05222")):
            source = root/(variant+suffix)/"curves.json"
            data = json.loads(source.read_text(encoding="utf-8"))
            points = [(row["ticks"]/1000,row["validation"]["summary"]["success"])
                      for row in data["history"] if row.get("validation")]
            x,y = zip(*points)
            axis.plot(x,y,marker="o",markersize=4,color=color,label=label)
        axis.axhline(.7,linestyle="--",color="#555",alpha=.4,label="Development target")
        axis.set(title=title,xlabel="Environment ticks (thousands)",ylim=(-.02,.78))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_locator(MultipleLocator(.2))
        axis.grid(axis="y",alpha=.22)
    axes[0].set_ylabel("Full-team escape on 16 validation scenarios")
    axes[-1].legend(loc="upper left",fontsize=8)
    fig.savefig(target,dpi=160)


if __name__=="__main__":
    main()
