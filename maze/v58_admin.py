"""A bounded learned correction to the unchanged timed route ranker."""
import json

import numpy as np

from .v57_admin import features, timed_scores


def candidate_rows(w,legal):
    base=features(w,legal)
    timed=timed_scores(base)
    common=np.asarray([w.tick==0,w.tick>0 and w.phase==0,w.phase==w.rules.daylight,
                       w.phase/w.rules.ticks,w.budget/8,sum(w.escaped)/len(w.positions),
                       max(0,w.rules.horizon-w.tick)/w.rules.horizon],
                       dtype=np.float32)
    tiled=np.broadcast_to(common,(len(legal),len(common)))
    x=np.column_stack((base,timed,tiled,base[:,0,None]*tiled))
    return x,timed


def residual_values(rows,timed,weights):
    reference=int(timed.argmax())
    return np.clip((rows-rows[reference])@weights,-1.,1.)


def controller(path,record=None):
    data=json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema")!=58:
        raise ValueError("Expected a V5.8 residual checkpoint")
    weights=np.asarray(data["weights"])
    scale=float(data["scale"])
    if weights.shape!=(39,) or not np.isfinite(weights).all() or not 0<=scale<=.5:
        raise ValueError("Invalid residual checkpoint")

    def choose(w,legal,rng):
        if len(legal)==1:
            return 0
        rows,timed=candidate_rows(w,legal)
        correction=residual_values(rows,timed,weights)
        score=timed+scale*correction
        chosen=int(score.argmax())
        if record is not None:
            record(dict(tick=w.tick,index=chosen,timed_index=int(timed.argmax()),score=float(score[chosen]),
                        timed=float(timed[chosen]),correction=float(scale*correction[chosen]),
                        swaps=legal[chosen],budget=w.budget))
        return chosen
    return choose
