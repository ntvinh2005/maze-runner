"""Select the experimental Arena model on the fixed development panel."""
import json
from pathlib import Path
from shutil import copyfile

ROOT=Path("artifacts/v591")
STEPS=(10000,25000,50000)


def main():
    scores=[]
    matchups=None
    for mark in STEPS:
        result=json.loads((ROOT/f"dev-{mark//1000}k.json").read_text(encoding="utf8"))
        rows=[r for r in result["rows"] if r["arm"]=="h4"]
        current={(r["size"],r["preset"],r["seed"]) for r in rows}
        if len(rows)!=8 or len(current)!=8 or (matchups is not None and matchups!=current):
            raise ValueError("Selection requires the eight preset matched development scenarios")
        if any(r["stochastic"] for r in rows):
            raise ValueError("Selection uses the deterministic development panel")
        matchups=current
        scores.append(dict(milestone=mark,full=sum(r["success"] for r in rows),escaped=sum(r["escaped"] for r in rows),
                           delivery=sum(r["key_delivery"] for r in rows),deaths=sum(5-r["survived"] for r in rows)))
    best=max(scores,key=lambda s:(s["full"],s["escaped"],s["delivery"],-s["deaths"],-s["milestone"]))
    source=f"actor.{best['milestone']}.pt"
    checkpoint=ROOT/"actor.best.pt"
    temp=checkpoint.with_suffix(".tmp")
    copyfile(ROOT/source,temp)
    temp.replace(checkpoint)
    (ROOT/"selection.json").write_text(json.dumps(dict(source=source,scores=scores,panel=sorted(matchups),
        rule="full escapes, individual escapes, key deliveries, fewer deaths, earliest milestone"),indent=2),encoding="utf-8")
    print(best,flush=True)


if __name__=="__main__":
    main()
