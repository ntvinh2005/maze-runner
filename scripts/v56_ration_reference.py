"""Record one legal pantry preparation and let the normal tactical actor continue."""
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from maze.v4_match import save
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v55 import actor_for
from maze.v55_match import rules_for
from maze.v56 import ROOT, Session56, match


class RationReference(Session56):
    def __init__(self,rules,seed):
        super().__init__(rules,seed,"c2",record=True)
        self.prepared=None

    def actions(self,*args,**kwargs):
        actions,entries=super().actions(*args,**kwargs)
        w=self.world
        if self.prepared is not None:
            i=self.prepared
            if w.active(i) and w.rations[i] and w.tools(i)[actions[i].tool][0]=="eat_ration" and (
                    w.satiety[i]>100-w.rules.meal):
                actions[i]=replace(actions[i],tool=0)
                self.tactical_frames[-1][i]["tool"]="none"
                self.frames[-1][i]["tool"]="none"
            return actions,entries
        for i,p in enumerate(w.positions):
            if p!=w.store or not w.active(i):
                continue
            pack=next((j for j,(kind,_) in enumerate(w.tools(i)) if kind=="pack"),None)
            if pack is not None:
                actions[i]=replace(actions[i],move=0,boost=0,tool=pack)
                self.tactical_frames[-1][i]["tool"]="pack"
                self.frames[-1][i]["tool"]="pack"
                self.prepared=i
                break
        return actions,entries


def main():
    init_worker()
    metrics=ROOT/"metrics/replay-gallery.json"
    gallery=json.loads(metrics.read_text(encoding="utf-8"))
    if "ration" in gallery and not gallery["ration"].get("reference"):
        return
    seed=gallery.get("multi-day",gallery["matched"]["c2"])["seed"]
    rules=rules_for("b0",preset="strong-night")
    session=RationReference(rules,seed)
    _,replay=match("c2",seed,actor_for(),rules=rules,record=True,session=session)
    replay["policies"]["runner"]="Scripted ration pickup and food reserve | Frozen A0 with programmed evasion"
    packed=next(e for e in replay["events"] if e["kind"]=="pack")
    eaten=next((e["tick"]+1 for e in replay["events"] if e["kind"]=="eat" and
                e["source"]=="eat_ration" and e["runner"]==packed["runner"]),None)
    departed=next((i+1 for i,f in enumerate(replay["frames"]) if i>=packed["tick"] and
                   not session.world.home(tuple(f["state"]["positions"][packed["runner"]]))),None)
    path=ROOT/"recordings/expedition-ration-reference.json"
    save(path,replay)
    assert verify52(json.loads(path.read_text(encoding="utf-8")))
    gallery["ration"]=dict(seed=seed,tick=packed["tick"]+1,runner=packed["runner"],eaten=eaten,departed=departed,
                           reference=True,path=path.name)
    save(metrics,gallery)
    print(gallery["ration"],flush=True)


if __name__=="__main__":
    main()
