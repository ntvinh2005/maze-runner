"""Measure a fixed action tape with or without actor-evidence recording."""
import argparse
import cProfile
import io
from pathlib import Path
import pstats
import sys
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v4_match import save
from maze.v53 import init_worker
from maze.v55 import actor_for
from maze.v591 import ROOT, Session591
from maze.v591_world import make_world, setup591


def measure(size,ticks):
    seed=59_100+size
    ref=actor_for()
    s=Session591(setup591("farming",size,discovery_log=False),seed,"born-c2")
    w=s.world
    tape=[]
    profile=cProfile.Profile()
    start=perf_counter()
    profile.enable()
    for _ in range(ticks):
        if w.done:
            break
        actions,_=s.actions(ref,None,"learned","scripted",None,"none")
        w.step5(actions)
        tape.append(actions)
    profile.disable()
    diagnostic_seconds=perf_counter()-start
    stream=io.StringIO()
    pstats.Stats(profile,stream=stream).strip_dirs().sort_stats("cumulative").print_stats(20)
    modes={}
    for record in (False,True):
        target=make_world(setup591("farming",size,discovery_log=record),seed)
        start=perf_counter()
        for actions in tape:
            target.step5(actions)
        elapsed=perf_counter()-start
        assert target.events==w.events and target.snapshot()==w.snapshot()
        modes["evidence" if record else "headless"]=dict(seconds=elapsed,ticks_per_second=len(tape)/elapsed)
    return dict(size=size,seed=seed,ticks=len(tape),reference_profile=stream.getvalue(),
                profile_seconds=diagnostic_seconds,fixed_action_tape=modes)


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks",type=int,default=100)
    cfg=parser.parse_args()
    result=[measure(size,cfg.ticks) for size in (17,25,31)]
    save(ROOT/"profile.json",result)
    print([(r["size"],r["fixed_action_tape"]) for r in result],flush=True)


if __name__=="__main__":
    main()
