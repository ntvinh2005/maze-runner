"""Geometric validation, privileged calm reference, and matched local benchmarks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from .v4_layout import earliest, flood, gate_edges, generate, neighbors
from .v4_match import save
from .v5_world import Action
from .v52_match import verify52
from .v53 import init_worker
from .v59 import ROOT, RUNNERS, Session59, load_actor, match
from .v59_world import CALENDAR, make_world, reward_snapshot, setup59
from .world import MOVES


class Oracle(Session59):
    """Privileged feasibility only. Every commanded move still passes legal simulation."""
    def __init__(self,rules,seed,record=False):
        super().__init__(rules,seed,"expedition-c2",record)
        self.maps={}

    def actions(self,*args,**kwargs):
        w=self.world
        self.before=reward_snapshot(w)
        result=[]
        self.active_ticks+=sum(w.active(i) for i in range(w.rules.population))
        self.transitions+=sum(w.active(i) for i in range(w.rules.population))
        ground=w.ground_keys()
        for i,p in enumerate(w.positions):
            if not w.active(i):
                result.append(Action())
                continue
            target=ground[0] if ground and not w.opened and not w.has_key(i) else w.layout.exit
            if target not in self.maps:
                self.maps[target]=flood(w.board,target)
            ds=self.maps[target]
            choices=[q for q in neighbors(p) if w.edge(p,q) and q in ds and ds[q]<ds[p]]
            if not choices:
                result.append(Action())
                continue
            q=min(choices,key=ds.__getitem__)
            result.append(Action(move=MOVES.index(tuple(b-a for a,b in zip(p,q)))))
        return result,[]


def layout_trial(size,seed):
    rules=setup59("navigation",size)
    base=generate(size,seed,training_modules=True,outer_modules=True)
    center=(size//2,)*2
    distance=flood(base.board,center)
    assert len(distance)==int(base.board.sum())
    assert len(base.gates)==4 and len({p for pair in base.gates for p in pair})==8
    assert all(base.board[p] for pair in base.gates for p in pair)
    assert len({base.zones[p] for p in distance if base.zones[p]>=3})==8
    assert base.key!=base.exit and base.key in distance and base.exit in distance
    path=flood(base.board,base.key)[base.exit]
    clock,_=earliest(base.board,center,0,rules,gate_edges(base),base.key)
    key_time=clock[base.key]
    clock,_=earliest(base.board,base.key,key_time,rules,gate_edges(base),base.exit)
    time=clock[base.exit]
    sectors=[min(distance[p] for p in distance if base.zones[p]==sector) for sector in range(3,11)]
    if time>rules.horizon:
        raise ValueError(f"Unreachable mission {size=} {seed=}")
    return dict(seed=seed,walkable=len(distance),spawn_to_key=distance[base.key],key_to_exit=path,
                timed_mission=time,timed_custody=time-key_time,sector_mean=mean(sectors),
                exit_return=distance[base.exit],modules=len(base.slots),fits_custody=time-key_time<rules.custody)


def layouts(args):
    report={}
    for size in args.size:
        rows=[layout_trial(size,6_310_000+j) for j in range(args.count)]
        world=make_world(setup59("navigation",size),6_319_999)
        legal=world.options()
        for edit in legal[1:2]:
            world.edit(edit,legal)
            while world.pending:
                world.step5([Action()]*world.rules.population)
                world.advance_admin()
        report[size]=dict(rows=rows,means={k:mean(r[k] for r in rows) for k in rows[0] if k!="seed"},
                          max_mission=max(r["timed_mission"] for r in rows),
                          sample_legal_menu=len(legal)-1,applied_swaps=sum(e["kind"]=="shift" for e in world.events))
        print(size,report[size]["means"],flush=True)
    save(args.out,report)


def trial(job):
    size,seed,preset,economy,runner,checkpoint,folder,history=job
    rules=setup59(preset,size,economy=economy,discovery_log=bool(folder))
    reference=runner=="oracle"
    session=Oracle(rules,seed,bool(folder)) if reference else None
    if runner=="expedition-init":
        model=load_actor(checkpoint.with_suffix(".initial.pt")) if checkpoint else load_actor(ROOT/"actor.initial.pt")
    else:
        model=load_actor(checkpoint) if runner=="expedition-learned" and checkpoint else None
    player="expedition-c2" if reference else "expedition-learned" if runner=="expedition-init" else runner
    if player=="expedition-learned" and history!="full":
        session=Session59(rules,seed,player,bool(folder),model,history=history)
    row,data=match(seed,rules,runner=player,record=bool(folder),model=model,session=session)
    if data:
        if reference:
            data["policies"]["runner"]="Privileged calm feasibility reference · scripted"
        elif runner=="expedition-init":
            data["policies"]["runner"]="V5.9 · Untrained option actor initialization"
        path=Path(folder)/f"{runner}-{size}-{seed}-{economy}.json"
        save(path,data)
        assert verify52(data)
        row["recording"]=str(path)
    return dict(size=size,preset=preset,economy=economy,runner=runner,history=history,**row)


def evaluate(args):
    start=perf_counter()
    if "oracle" in args.runner and args.preset!="navigation":
        raise ValueError("Oracle diagnostic is restricted to calm navigation")
    jobs=[(m,args.seed+j,args.preset,economy,runner,args.checkpoint,args.recordings,h)
          for m in args.size for j in range(args.count) for economy in args.economy for runner in args.runner
          for h in args.history]
    results=[]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) as pool:
            for row in pool.map(trial,jobs):
                results.append(row)
                save(args.out,dict(rows=results,seconds=perf_counter()-start))
                print(row["size"],row["runner"],row["success"],row["ticks"],flush=True)
    else:
        for job in jobs:
            results.append(trial(job))
            save(args.out,dict(rows=results,seconds=perf_counter()-start))


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(required=True)
    gen=sub.add_parser("layouts")
    gen.add_argument("--size",type=int,nargs="+",choices=CALENDAR,default=[31,41,51])
    gen.add_argument("--count",type=int,default=100)
    gen.add_argument("--out",type=Path,default=ROOT/"layouts.json")
    gen.set_defaults(run=layouts)
    ev=sub.add_parser("evaluate")
    ev.add_argument("--size",type=int,nargs="+",choices=CALENDAR,default=[31])
    ev.add_argument("--count",type=int,default=8)
    ev.add_argument("--workers",type=int,default=4)
    ev.add_argument("--seed",type=int,default=6_500_000)
    ev.add_argument("--preset",default="farming")
    ev.add_argument("--economy",nargs="+",default=["activity-based"])
    ev.add_argument("--runner",nargs="+",choices=[*RUNNERS,"expedition-init","oracle"],default=["expedition-c2"])
    ev.add_argument("--checkpoint",type=Path)
    ev.add_argument("--history",nargs="+",choices=("full","capability","none","shuffle"),default=["full"])
    ev.add_argument("--recordings",type=Path)
    ev.add_argument("--out",type=Path,default=ROOT/"evaluation.json")
    ev.set_defaults(run=evaluate)
    args=p.parse_args()
    args.run(args)


if __name__=="__main__":
    main()
