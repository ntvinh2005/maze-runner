"""Publish four matched development replays from simulator checkpoints."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from maze.v4_match import save
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v54 import MODES, TRAINING, field_rules, load_actor, run


def main():
    init_worker()
    root=Path("artifacts/v54")
    rules=field_rules("strong-night")
    policies={mode:load_actor(mode,None if mode=="a0" else TRAINING/mode/"best.pt") for mode in MODES}
    cases=[]
    for seed in range(5_843_500,5_843_508):
        rows={mode:run(rules,seed,mode,model)[0] for mode,model in policies.items()}
        escapes=[r["escaped"] for r in rows.values()]
        homes=[r["audit"]["tick_stats"].get("completed_glade",0) for r in rows.values()]
        cases.append(((max(escapes)-min(escapes),sum(escapes),max(homes)-min(homes)),seed))
    _,seed=max(cases)
    summary={}
    for mode,actor in policies.items():
        row,replay,_=run(rules,seed,mode,actor,record=True)
        path=root/"recordings"/f"strategy-{mode}-matched.json"
        save(path,replay)
        verify52(json.loads(path.read_text(encoding="utf-8")))
        focus=next(((i+1,j,d["reason"]) for i,f in enumerate(replay["frames"][9:],9)
                   for j,d in enumerate(f["strategy54"]) if d and d["reason"] in ("danger","blocked")
                   and f["state"]["health"][j]>0), (15,0,"early exploration"))
        summary[mode]=dict(row,replay=str(path),focus=focus)
        print(mode,seed,row["escaped"],row["survived"],focus,flush=True)
    save(root/"metrics"/"replay-gallery.json",dict(seed=seed,selection="Largest escape spread among eight development seeds",
                                                  groups=summary))


if __name__=="__main__":
    main()
