"""Training-only configuration and value inputs for the V5.9.1 continuation."""
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256

import numpy as np
import torch
from torch import nn

from .v4_world import manhattan
from .v54_strategy import critic_input
from .v59_actor import Critic59
from .v591_world import setup591

CRITIC_GLOBAL=21
CRITIC_AGENT=24
POPULATION=5
CAPABILITIES=("sprinter","scout","guardian","climber","sentinel")
OBJECTIVES=("key","exit","glade","task","frontier")
PRESETS={
    "single":(1,0),
    "day-threat":(2,0),
    "limited-night":(1,1),
}
LEVELS=("single","day-threat","limited-night","light")
FAMILIES=("pantry","assistance","commitment","threat","mission")


def survival_rules(size,preset):
    """Only explicitly named training presets change the creature counts."""
    if preset not in PRESETS:
        return setup591(preset,size)
    day,night=PRESETS[preset]
    return replace(setup591("light",size),day_creatures=day,night_creatures=night)


@lru_cache(maxsize=256)
def design(seed,block,level):
    goal_rng=np.random.default_rng([seed,block,514])
    need_rng=np.random.default_rng([seed,block,789])
    menu=[(17,"farming"),(25,"farming"),(25,"farming"),(31,"farming"),
          (25,"farming"),(31,"farming"),
          *((17,level),)*4,*((25,level),)*8,*((31,level),)*6]
    # Exactly 25% Farming anchors. Conditions and reset assignments have
    # independently balanced permutations within each 24-episode block.
    goal_rng.shuffle(menu)
    resets=[None]*18+list(FAMILIES)+[FAMILIES[block%len(FAMILIES)]]
    need_rng.shuffle(resets)
    return tuple(zip(menu,resets))


def survival_job(seed,index,level):
    block,slot=divmod(index,24)
    (size,preset),reset=design(seed,block,level)[slot]
    return (151_000_000+(seed%10000)*20000+index,size,preset),reset


def rich_state(session):
    w=session.world
    size=w.rules.size
    count=len(w.positions)
    distances=[[manhattan(a,b)/size for b in w.positions] for a in w.positions]
    carriers=[j for j in w.loyal if w.has_key(j)]
    enemies=[beast.pos for beast in w.creatures]
    keys=w.ground_keys()
    home=(size//2,size//2)
    cycle=w.tick%w.rules.ticks
    pressure=sum(w.active(i) and any(manhattan(p,q)<=4 for q in enemies)
                 for i,p in enumerate(w.positions))
    base=critic_input(w).tolist()
    base[8]=float(bool(carriers))  # Training-only feature replaces constant Energy.
    global_values=[*base,cycle/w.rules.ticks,(w.rules.daylight-cycle)/w.rules.ticks,
                   (w.rules.horizon-w.tick)/w.rules.horizon,pressure/count,
                   min(1.,max(0,w.tick-getattr(w,"custody_start",w.tick))/max(1,w.rules.custody))
                   if carriers else 0.,len(keys)/2,
                   sum(distances[i][j] for i in range(count) for j in range(i))/max(1,count*(count-1)/2)]
    agents=[[0.]*CRITIC_AGENT for _ in range(POPULATION)]
    for i,(p,mind) in enumerate(zip(w.positions,session.minds)):
        active=w.active(i)
        close=min((manhattan(p,q) for q in enemies),default=size)/size
        objective=getattr(getattr(mind,"last_goal",None),"kind",None)
        commitment=getattr(mind,"commitment",None)
        values=[1.,float(active),float(w.escaped[i]),w.health[i]/3,w.satiety[i]/100,
                float(w.rations[i]),p[0]/size,p[1]/size,
                manhattan(p,w.layout.exit)/size,manhattan(p,home)/size,
                min((manhattan(p,q) for q in keys),default=size)/size,
                float(i in carriers),close,min((distances[i][j] for j in carriers if j!=i),default=1.),
                min((distances[i][j] for j in range(count) if j!=i and w.active(j)),default=1.),
                w.stagger[i]/4,
                *[float(w.capabilities[i]==k) for k in CAPABILITIES],
                (1+OBJECTIVES.index(objective))/len(OBJECTIVES) if objective in OBJECTIVES else 0.,
                float(commitment is not None),
                float(w.home(p))]
        agents[i]=values
    return np.asarray([*global_values,*(item for row in agents for item in row)],dtype=np.float32)


class SurvivalCritic(nn.Module):
    """Shared per-inhabitant encoding and masked pooling, no identity slots."""
    def __init__(self):
        super().__init__()
        self.agent=nn.Sequential(nn.Linear(CRITIC_AGENT,32),nn.Tanh(),nn.Linear(32,24),nn.Tanh())
        self.value=nn.Sequential(nn.Linear(CRITIC_GLOBAL+48,64),nn.Tanh(),nn.Linear(64,1))

    def forward(self,x):
        header=x[...,:CRITIC_GLOBAL]
        agents=x[...,CRITIC_GLOBAL:].reshape(*x.shape[:-1],POPULATION,CRITIC_AGENT)
        mask=agents[...,:1].bool()
        encoded=self.agent(agents)
        avg=(encoded*mask).sum(-2)/mask.sum(-2).clamp_min(1)
        maximum=encoded.masked_fill(~mask,-1.).amax(-2)
        return self.value(torch.cat((header,avg,maximum),-1))


def critic_for(kind):
    return SurvivalCritic() if kind=="survival-1" else Critic59()


def value_input(session,kind):
    return rich_state(session) if kind=="survival-1" else critic_input(session.world)


def path_digest(path):
    return sha256(path.read_bytes()).hexdigest()
