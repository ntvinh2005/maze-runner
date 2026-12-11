"""Record a controlled zero-satiety route to the pantry from a normal spawn."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v4_layout import flood, neighbors
from maze.v4_match import save
from maze.v5_world import Action
from maze.v52_match import verify52
from maze.v55 import actor_for
from maze.v581 import match as run
from maze.v591 import ROOT, Session591
from maze.v591_world import setup591
from maze.v59_world import reward_snapshot
from maze.world import MOVES


class PantryReference(Session591):
    def __init__(self,rules,seed):
        super().__init__(rules,seed,"born-c2",True)
        w=self.world
        self.distances=flood(w.board,w.store,w.edge)
        self.runner=max(range(len(w.positions)),key=lambda i:self.distances[w.positions[i]])
        self.returning=False

    def actions(self,*args,**kwargs):
        w=self.world
        self.before=reward_snapshot(w)
        self.transitions+=sum(w.active(i) for i in range(len(w.positions)))
        batch=[Action() for _ in w.positions]
        i=self.runner
        p=w.positions[i]
        self.returning|=w.starved[i]
        self.minds[i].goal_label="Reach food" if self.returning else "Leave the pantry"
        if self.returning and p==w.store:
            if w.starved[i]:
                batch[i]=Action(tool=w.tools(i).index(("eat_store",None)))
        elif w.locomotion_allowed(i):
            choices=[q for q in neighbors(p) if w.edge(p,q) and w.home(q) and
                     (self.distances[q]<self.distances[p] if self.returning else self.distances[q]>self.distances[p])]
            if choices:
                q=choices[0]
                batch[i]=Action(move=MOVES.index(tuple(b-a for a,b in zip(p,q))))
        return batch,[]


def main():
    rules=setup591(size=25,initial_satiety=1.2,ticks=30,daylight=18,days=1,discovery_log=True)
    seed=591177
    session=PantryReference(rules,seed)
    _,body=run(seed,rules,actor_for(),"e0",record=True,session=session,
               label="Controlled demo · low satiety and a legal return to the pantry")
    body["schema"]=591
    body["expedition"]=dict(records=session.analytics,initial=session.initial_evidence)
    body["demonstration"]=dict(runner=session.runner,starvation_tick=next(i for i,f in enumerate(body["frames"],1)
                       if f["state"]["starved"][session.runner]))
    assert verify52(body)
    save(ROOT/"recordings"/"starving-to-pantry.json",body)
    print(session.runner,[(e["tick"],e["kind"]) for e in body["events"]
                          if e["kind"] in ("eat","recovered")],flush=True)


if __name__=="__main__":
    main()
