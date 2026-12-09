"""Controlled memory fixtures with deterministic local crops and matched branches."""
import argparse
from pathlib import Path

import numpy as np

from .cognition import Mind, action
from .evaluate import write_json
from .world import MOVES


def crop(layout,point,home):
    result = np.zeros((9,7,7),np.float32)
    result[0] = 1
    y,x = point
    for a in range(7):
        for b in range(7):
            p = (y+a-3,x+b-3)
            if p in layout:
                result[0,a,b] = 0
                result[1,a,b] = p==home
    return result


def backtrack(length,retain):
    home = (0,0)
    layout = {(0,x) for x in range(length+1)}
    mind = Mind()
    for tick in range(length+1):
        if not retain:
            mind.cells.clear()
        mind.observe(crop(layout,mind.position,home),tick,False,False)
        if tick<length:
            mind.move((0,1))
    parents = mind.routes()
    if home not in parents or mind.cells[home].feature!="glade":
        return None
    return len(mind.path(home,parents))


def reconfigure(length):
    layout = {(y,x) for y in (0,1) for x in range(length+1)}
    home = (0,0)
    mind = Mind()
    mind.observe(crop(layout,home,home),0,False,False)
    for x in range(1,length+1):
        mind.move((0,1))
        mind.observe(crop(layout,mind.position,home),x,False,False)
    blocked = (0,length-1)
    layout.remove(blocked)
    remembered = blocked in mind.routes()
    mind.observe(crop(layout,mind.position,home),length+1,True,True)
    route = mind.path(home,mind.routes())
    return dict(length=length,old_path_available_before_observation=remembered,
                success=all(p in layout for p in route) and blocked not in route and route[-1]==home,
                route_length=len(route),staled_remote_cell=mind.cells[home].seen<mind.stale_since)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    lengths = list(range(5,13))
    scores = dict(B1=[dict(length=n,memory=backtrack(n,True),local_only=backtrack(n,False)) for n in lengths],
                  B7=[reconfigure(n) for n in lengths])
    write_json(args.out,scores)
    print("B1 memory/local-only",sum(r["memory"] is not None for r in scores["B1"]),
          sum(r["local_only"] is not None for r in scores["B1"]),"of",len(lengths))
    print("B7 replanning",sum(r["success"] for r in scores["B7"]),"of",len(lengths))


if __name__=="__main__":
    main()

