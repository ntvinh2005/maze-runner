"""Matched 31 × 31 controls for needs and a legal Glade preparation policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from .v4_layout import earliest, flood
from .v4_match import save
from .v5_world import Action
from .v52_bench import towards, one_tool
from .v53 import init_worker
from .v55 import actor_for, aggregate
from .v55_match import Session55, rules_for, run

CONTROLS={"navigation":"navigation","needs":"needs","farm":"farming","prepared":"farming",
          "light":"light","strong-night":"strong-night"}
ACTOR=None


class PreparedSession(Session55):
    """In this control only, a legal scripted Glade work shift precedes exploration."""
    def __init__(self,rules,seed):
        super().__init__(rules,seed,"b0")
        self.preparation=0
        self.ready=False
        self.prepared_inventory=None
        self.harvested=set()

    def actions(self,*args,**kwargs):
        actions,entries=super().actions(*args,**kwargs)
        w=self.world
        if w.tick>=47 or self.ready:
            if self.prepared_inventory is None:
                self.prepared_inventory=dict(tick=w.tick,stock=w.food,rations=sum(w.rations))
            return actions,entries
        if len(self.harvested)>=3 and sum(w.rations)==w.rules.population:
            self.ready=True
            self.prepared_inventory=dict(tick=w.tick,stock=w.food,rations=sum(w.rations))
            return actions,entries
        for i in range(w.rules.population):
            if not w.active(i):
                continue
            p=w.positions[i]
            plot=w.crops[i] if i<len(w.crops) and i not in self.harvested else None
            if plot:
                if p!=plot.cell:
                    actions[i]=towards(w,i,plot.cell)
                    continue
                kind={"empty":"plant","planted":"tend","growing":"tend","ready":"harvest"}[plot.status]
                actions[i]=one_tool(w,i,kind,i)
                self.preparation+=1
                if kind=="harvest" and actions[i].tool:
                    self.harvested.add(i)
            elif not w.rations[i]:
                actions[i]=one_tool(w,i,"pack") if p==w.store else towards(w,i,w.store)
            else:
                actions[i]=Action()
        return actions,entries


def worker(job):
    global ACTOR
    scenario,seed=job
    if ACTOR is None:
        ACTOR=actor_for()
    rules=rules_for("b0",CONTROLS[scenario],31,explicit_unlock=True)
    session=PreparedSession(rules,seed) if scenario=="prepared" else Session55(rules,seed,"b0")
    w=session.world
    key=w.layout.key
    home=(rules.size//2,)*2
    start=min(earliest(w.board,p,0,rules,w.gate_edges,key)[0][key] for p in w.positions)
    earliest_return=earliest(w.board,key,start,rules,w.gate_edges,home)[0][home]
    geometric=flood(w.board,key)[w.layout.exit]
    row,_,_=run("b0",rules,seed,ACTOR,session=session)
    row["preparation_actions"]=session.preparation if scenario=="prepared" else 0
    row["prepared_inventory"]=session.prepared_inventory if scenario=="prepared" else None
    row["earliest_key_return"]=earliest_return
    row["walk_key_to_exit"]=geometric
    row["scale"]=dict(daylight=rules.daylight,daylight_feature=rules.daylight/40,
                      horizon_feature=rules.horizon/360,key_to_exit_feature=geometric/24)
    return row


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seed",type=int,default=5_874_000)
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    start=perf_counter()
    groups={}
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for name in CONTROLS:
            rows=list(pool.map(worker,[(name,s) for s in range(args.seed,args.seed+args.count)]))
            groups[name]=dict(summary=aggregate(rows),rows=rows)
            print(name,groups[name]["summary"]["wins"],groups[name]["summary"]["opened"],flush=True)
            save(args.out,dict(groups=groups,seconds=perf_counter()-start))


if __name__=="__main__":
    main()
