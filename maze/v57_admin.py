"""Rank legal maze configurations using paired effects and timed routes."""
import json
from functools import lru_cache

import numpy as np
import torch

from .v4_layout import earliest, flood
from .v53_admin import ADMIN_PATH, admin_rows, geometry, load_admin
from .v57_world import apply_swaps

WIDTH=24


def timed_routes(w,board,cache):
    live=[(i,p) for i,p in enumerate(w.positions) if w.active(i)]
    def route(p,tick):
        key=p,tick
        if key not in cache:
            cache[key]=earliest(board,p,tick,w.rules,w.gate_edges)[0]
        return cache[key]
    arrivals=[route(p,w.tick) for i,p in live]
    fallback=w.rules.horizon+w.rules.ticks
    exit_at=w.layout.exit
    exit_times=[a.get(exit_at,fallback) for a in arrivals]
    home=(w.rules.size//2,)*2
    keys=[]
    if not w.opened:
        for (i,_),arrival in zip(live,exit_times):
            if w.has_key(i):
                keys.append(arrival)
        for key in w.ground_keys():
            take=min(a.get(key,fallback) for a in arrivals)
            keys.append(route(key,take).get(exit_at,fallback) if take<fallback else fallback)
    keys=sorted(keys) or [min(exit_times)]
    distance=flood(board,exit_at)
    waiting=[max(0,a-w.tick-distance[p]) for (_,p),a in zip(live,exit_times)]
    return (np.asarray([keys[0],keys[-1],np.mean(exit_times),max(exit_times),
                       np.mean([a.get(home,fallback) for a in arrivals]),w.tick+np.mean(waiting)])
            -w.tick)/w.rules.size


def features(w,legal):
    if len(legal)==1:
        return np.zeros((1,WIDTH))
    active=[(i,p) for i,p in enumerate(w.positions) if w.active(i)]
    normal=geometry(w,w.board,active)
    timed=timed_routes(w,w.board,{})
    rows=np.zeros((len(legal),WIDTH),np.float32)
    for j,edit in enumerate(legal[1:],1):
        board=apply_swaps(w.board,edit)
        distance=geometry(w,board,active)-normal
        schedule=timed_routes(w,board,{})-timed
        outside=sum(not w.home(p) for _,p in active)/len(active)
        progress=w.tick/w.rules.horizon
        rows[j]=[len(edit)/3,len(edit)*w.rules.edit_cost,*distance,*schedule,
                 float(w.opened),outside,progress,w.budget/max(1,w.rules.budget),
                 (w.rules.daylight-w.phase)/w.rules.ticks,len(w.creatures)/8,
                 schedule[0]*outside,schedule[2]*progress,
                 min((abs(p[0]-b[0])+abs(p[1]-b[1]) for _,p in active for _,b in edit))/w.rules.size,
                 len({int(w.layout.zones[b]) for _,b in edit})/3]
    return rows


def geometry_index(rows):
    score=rows[:,2]*.95+rows[:,3]*.13+rows[:,5]*.56+rows[:,6]*.22-.12*rows[:,0]
    return int(score.argmax())


def timed_scores(rows):
    return rows[:,8]*.85+rows[:,9]*.1+rows[:,10]*.55+rows[:,11]*.16+.09*rows[:,13]-.19*rows[:,0]


def timed_index(rows):
    return int(timed_scores(rows).argmax())


@lru_cache(maxsize=1)
def historical():
    return load_admin(ADMIN_PATH)


def historical_index(w,legal):
    elementary=list(dict.fromkeys(swap for edit in legal[1:] for swap in edit))
    rows=admin_rows(w,[None,*elementary])
    with torch.inference_mode():
        raw=historical()(torch.from_numpy(rows),torch.ones(len(rows),dtype=torch.bool))[0].numpy()
    values=dict(zip(elementary,raw[1:]))
    return int(np.argmax([raw[0],*[np.mean([values[swap] for swap in edit]) for edit in legal[1:]]]))


def controller_for(name):
    if name=="static":
        return None
    if name=="ranking57":
        from .v57 import ADMIN
        weights=np.asarray(json.loads(ADMIN.read_text(encoding="utf-8"))["weights"])
        if weights.shape!=(WIDTH,) or not np.isfinite(weights).all():
            raise ValueError("Invalid Administrator checkpoint")
    def choose(w,legal,rng):
        if len(legal)==1:
            return 0
        if name=="random":
            return int(rng.integers(len(legal)))
        if name in ("historical57","transferred"):
            return historical_index(w,legal)
        rows=features(w,legal)
        if name=="ranking57":
            return int((rows@weights).argmax())
        return geometry_index(rows) if name=="geometry57" else timed_index(rows)
    return choose
