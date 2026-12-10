"""Select real showcase recordings and verified matched full-game outcomes."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from maze.v4_match import save
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v55 import CHECKPOINT, ROOT, actor_for
from maze.v55_guidance import events_for
from maze.v55_match import LABELS, rules_for, run


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recordings(mode,seed,path,model,effective):
    row,data,_=run(effective,rules_for(effective),seed,model,record=True,policy_label=LABELS[mode])
    save(path,data)
    verify52(load(path))
    return row,data


def find_carrier(replay):
    e=next(e for e in replay["events"] if e["kind"]=="exit_unlocked")
    carrier=e["runner"]
    decisions=[]
    for tick in range(e["tick"]+1,min(e["tick"]+8,len(replay["frames"]))):
        data=replay["frames"][tick]["evacuation"][carrier]
        if data is None:
            break
        decisions.append(dict(tick=tick+1,chosen=data["tool"],said=data["message"]))
        if data["tool"]=="leave_maze":
            break
    return dict(tick=e["tick"]+1,runner=carrier,decisions=decisions)


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=CHECKPOINT)
    args=p.parse_args()
    old=actor_for()
    learned,learned_mode=actor_for(args.checkpoint)
    controls=load(ROOT/"metrics/full-controls.json")["groups"]
    by_seed={r["seed"]:r for r in controls["b0"]["rows"]}
    candidates=load(ROOT/"metrics/full-trained.json")["groups"]["b4"]["rows"]
    seed=max(candidates,key=lambda b:(b["success"]-by_seed[b["seed"]]["success"],
                                      b["escaped"]-by_seed[b["seed"]]["escaped"],
                                      b["survived"]-by_seed[b["seed"]]["survived"],-b["seed"]))["seed"]
    output={"matched":{}}
    for mode,actor,effective in (("b0",old,"b0"),("b4",learned,learned_mode)):
        path=ROOT/"recordings"/f"evacuation-{mode}-matched.json"
        summary,data=recordings(mode,seed,path,actor,effective)
        output["matched"][mode]=dict(seed=seed,escaped=summary["escaped"],alive=summary["survived"],
                                     unlock=summary["funnel"]["unlock"],path=path.as_posix())
    wins=[r for r in controls["b3"]["rows"] if r["success"]]
    carrier_seed=(wins or [dict(seed=5_843_506)])[0]["seed"]
    row,replay=recordings("b3",carrier_seed,ROOT/"recordings/evacuation-carrier.json",old,"b3")
    output["carrier"]=dict(seed=carrier_seed,escaped=row["escaped"],**find_carrier(replay))
    for mode,rows in (("b2",controls["b2"]["rows"]),("b4",candidates)):
        best=sorted(rows,key=lambda row:(row["funnel"]["relayed_deliveries"],row["funnel"]["exit_deliveries"]),reverse=True)[:8]
        for row in best:
            actor,effective=(old,"b2") if mode=="b2" else (learned,learned_mode)
            seed=row["seed"]
            _,data,_=run(effective,rules_for(effective),seed,actor,record=True,policy_label=LABELS[mode])
            evidence=events_for(data,0)
            if evidence.get("redirected") or evidence.get("relay"):
                name=f"evacuation-{mode}-information.json"
                target=ROOT/"recordings"/name
                save(target,data)
                verify52(load(target))
                output[mode+"_information"]=dict(path=name,seed=seed,events=evidence)
                break
    save(ROOT/"metrics/replay-gallery.json",output)
    print(output,flush=True)


if __name__=="__main__":
    main()
