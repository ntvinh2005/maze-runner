"""Legal candidate encoding and bounded branching for the strategic Administrator."""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .evaluate import episode
from .world import FLOOR, WALL, adjacent, distances

# The first ten features use exactly the legacy global-observation layout.
WIDTH = 41


def separation(a,b):
    return abs(a[0]-b[0])+abs(a[1]-b[1])


def mission_maps(world,board):
    home = (world.rules.size//2,)*2
    landmarks = [sorted(world.artifacts), world.plates if not world.solved else [],
                 [world.exit], [home]]
    return [[distances(board,p,unlocked=(index==2))[0] for p in group]
            for index,group in enumerate(landmarks)]


def group_lengths(group,positions,missing):
    return np.array([min((d.get(p,missing) for d in group),default=0) for p in positions],np.float32)


def encoded_candidates(world):
    """Encode current-board geometry. No controller or future rollout enters this function."""
    board,legacy,legal = world.global_observation()
    n = world.rules.size
    rows = np.zeros((len(legal),WIDTH),np.float32)
    rows[:,:10] = legacy
    active = [p for j,p in enumerate(world.positions) if world.active(j)]
    if not active:
        return board,rows,legal
    before = mission_maps(world,world.board)
    base = [group_lengths(group,active,n*n) for group in before]
    patrols = [p.position for p in world.patrols]
    primary = 0 if world.artifacts else 1 if not world.solved else 2
    rows[:len(world.choices()),10:18] = [
        world.rules.edit_cost*4, int(world.night),world.phase_clock,
        len(active)/world.rules.runners, len(patrols)/8, np.mean(base[primary])/n,
        np.max(base[2])/n, np.mean(base[3])/n]
    rows[0,10] = 0.
    for i,(opening,closing) in enumerate(world.choices()[1:],1):
        changed = world.board.copy()
        changed[opening],changed[closing] = FLOOR,WALL
        after = mission_maps(world,changed)
        delta = [group_lengths(group,active,n*n)-prior for group,prior in zip(after,base)]
        features = [v for d in delta for v in (d.mean()/n,d.max()/n,d.min()/n)]
        close_dist,_ = distances(world.board,closing,unlocked=primary==2)
        on_old_route = []
        for p in active:
            alternatives = before[primary]
            target = min(alternatives,key=lambda d:d.get(p,n*n),default={})
            on_old_route.append(p in target and p in close_dist and closing in target
                                and target[p]==close_dist[p]+target[closing])
        ds = [separation(p,closing) for p in active]
        od = [separation(p,opening) for p in active]
        from_patrol = min((separation(p,closing) for p in patrols),default=n)
        near_plate = min((separation(p,closing) for p in world.plates),default=n)
        step_blocked = sum(d==1 for d in ds)
        features += [
            np.mean(on_old_route), np.mean(delta[primary]>0), np.mean(delta[primary]<0),
            min(ds)/n,min(od)/n,step_blocked/world.rules.runners,from_patrol/n,near_plate/n,
            sum(world.board[p]==FLOOR for p in adjacent(closing))/4,
            sum(world.board[p]==FLOOR for p in adjacent(opening))/4,
            (min(ds)-min(od))/n]
        rows[i,18:] = features
    return board,rows,legal


def heuristic(rows,legal):
    """Geometry-only edit ranking; preserve budget when the proxy has no positive gain."""
    phase = 0 if rows[0,7]>0 else 1 if rows[0,6]==0 else 2
    base = 18+3*phase
    scores = 2.2*rows[:,base]+.85*rows[:,base+1]+.25*rows[:,24]+.24*rows[:,30]+.22*rows[:,31]
    scores += .17*rows[:,35] + .10*rows[:,27] - .35*rows[:,32] - .11*rows[:,10]
    scores[0] = .08
    return np.where(legal,scores,-np.inf)


class EditPolicy(nn.Module):
    def __init__(self,cutoff=0.):
        super().__init__()
        self.cutoff = cutoff
        self.encode = nn.Sequential(nn.Linear(WIDTH,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
        self.context = nn.Sequential(nn.Linear(96,48),nn.SiLU())
        self.effect = nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.value = nn.Linear(48,1)

    def observe(self,world):
        return encoded_candidates(world)

    def effects(self,features,mask):
        embedded = self.encode(features)
        mean = (embedded*mask[...,None]).sum(-2)/mask.sum(-1,keepdim=True)
        peak = embedded.masked_fill(~mask[...,None],-torch.inf).amax(-2)
        context = self.context(torch.cat((mean,peak),dim=-1))
        shared = context.unsqueeze(-2).expand_as(embedded)
        effect = self.effect(torch.cat((embedded,shared),dim=-1)).squeeze(-1)
        return effect-effect[...,0:1],self.value(context).squeeze(-1)

    def forward(self,board,features,mask):
        effect,value = self.effects(features,mask)
        scores = 5*(effect-self.cutoff*(1-features[...,9]))
        return scores.masked_fill(~mask,-torch.inf),value


def pick_actions(rows,legal,rng,limit):
    order = np.argsort(-heuristic(rows,legal),kind="stable")
    edits = [int(i) for i in order if i and legal[i]]
    if len(edits)<=limit:
        return [0,*edits]
    count = (limit+1)//2
    more = rng.choice(edits[count:],size=limit-count,replace=False).tolist()
    return [0,*edits[:count],*more]


def branch(world,team,action):
    clone = deepcopy(world)
    # Share the frozen inference module only. Copy all episode-local state and its RNG.
    runner = deepcopy(team,{id(team.model):team.model})
    row,_ = episode(world.rules,world.seed,admin="static",controller=runner,world=clone,
                    first_edit=action)
    return {key:row[key] for key in ("success","ticks","escaped","eliminated","puzzle",
                                     "artifacts","cost","admin_return") if key in row}


@dataclass
class Fork:
    seed: int
    tick: int
    rows: np.ndarray
    legal: np.ndarray
    outcomes: dict

    @property
    def values(self):
        origin = self.outcomes[0]["admin_return"]
        return {action:row["admin_return"]-origin for action,row in self.outcomes.items()}

    @property
    def best(self):
        # A tie keeps no-op, including an edit with no future outcome advantage.
        return max(self.values,key=lambda action:(self.values[action],-action))

    def json(self):
        return dict(seed=self.seed,tick=self.tick,legal=int(self.legal.sum()),best=self.best,
                    values=self.values,outcomes=self.outcomes)


def counterfactual(world,team,rng,limit):
    _,rows,legal = encoded_candidates(world)
    actions = pick_actions(rows,legal,rng,limit)
    return Fork(world.seed,world.tick,rows,legal,{i:branch(world,team,i) for i in actions})

