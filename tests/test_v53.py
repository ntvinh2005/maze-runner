import json
from time import perf_counter

import numpy as np
import pytest
import torch

from maze.v4_world import Creature,manhattan
from maze.league53 import historical_opponents
from maze.v521 import TEAM
from maze.v52_agents import load52
from maze.v52_match import Session52,play,setup as rules_for,verify52
from maze.v53_admin import Administrator53,admin_rows
from maze.v53_learning import discounted,faction_rewards,optimize_ppo,stats


@pytest.fixture
def sampled_rollout():
    torch.set_num_threads(1)
    model=load52(TEAM)
    rules=rules_for(13,"farming",economy="balanced",days=1,ticks=18,daylight=12)
    trace=[]
    transitions=[]
    session=Session52(rules,173)
    row,_,_=play(rules,173,"learned",model=model,collect=True,sample=True,trace=trace,session=session,
                 transition_events=transitions)
    returns=discounted(faction_rewards(row,transitions,rules.population,"loyal"))
    items=[(entry,logp,value,float(returns[tick])) for tick,_,entry,logp,value in trace]
    return model,items


def test_unmodified_joint_policy_ratio_is_one_on_recorded_actions(sampled_rollout):
    model,items=sampled_rollout
    logs,_,entropy,_=stats(model,[e[0] for e in items])
    old=torch.tensor([e[1] for e in items])
    assert torch.allclose((logs-old).exp(),torch.ones_like(old),rtol=2e-5,atol=2e-5)
    assert torch.isfinite(entropy).all()


def test_planned_tool_substitution_does_not_change_probability(sampled_rollout):
    model,items=sampled_rollout
    entry=next(e[0] for e in items if len(e[0][3])-e[0][4]>1)
    masked=(*entry[:11],False)
    changed=(*entry[:10],(entry[10]+1)%(len(entry[3])-entry[4]),False)
    assert torch.allclose(stats(model,[masked])[0],stats(model,[changed])[0],atol=1e-7)


def test_ppo_gradients_finite_and_terminal_rewards(sampled_rollout):
    model,items=sampled_rollout
    opt=torch.optim.Adam(model.parameters(),lr=.0001)
    metrics=optimize_ppo(model,opt,items,np.random.default_rng(1),minibatch=48)
    assert metrics["updates"]>0 and np.isfinite(metrics["gradient_norm"])
    assert np.allclose(discounted([1,2,3],.5),[2.75,3.5,3.])
    batch=[[{"kind":"exit_unlocked","tick":0},{"kind":"eliminated","tick":1}],[]]
    result=faction_rewards(dict(ticks=2,success=True),batch,5,"loyal")
    assert np.allclose(result,[.18-.12-.0007,1.-.0007])


def test_wallclock_cutoff_is_explicitly_truncated():
    rules=rules_for(17)
    row,replay,entries=play(rules,82,record=True,deadline=perf_counter()-1)
    assert row["truncated"] and row["ticks"]==0 and replay is None and entries==[]


def test_predator_replay_compatibility_and_existing_night_counts():
    old=rules_for(17,"strong-night")
    new=rules_for(17,"predator-night",predator="combined",days=1)
    assert (old.day_creatures,old.night_creatures,old.night_chase)==(new.day_creatures,new.night_creatures,new.night_chase)
    row,replay,_=play(new,542,record=True)
    assert row["night_creature_cells"]>0 and verify52(json.loads(json.dumps(replay)))


def test_burst_only_follows_legal_edges_and_applies_normal_damage():
    rules=rules_for(17,"predator-night",predator="burst",day_creatures=0)
    w=Session52(rules,137).world
    w.tick=rules.daylight
    places=[tuple(q) for q in np.argwhere(w.board) if not w.home(tuple(q))]
    a,b=next((a,b) for a in places for b in places if manhattan(a,b)==1 and w.edge(a,b,creature=True))
    w.positions[0]=b
    beast=Creature(0,a,True,state="chase",target=0,last=b,seen=w.tick)
    w.creature_extra_step(beast)
    assert beast.pos==b and w.health[0]==w.max_health[0]-1
    w.tick+=2
    beast.pos=a
    w.creature_extra_step(beast)
    assert beast.pos==a and sum(e["kind"]=="pursuit_burst" for e in w.events)==1


def test_administrator_features_include_both_ground_keys_and_lawful_noop():
    rules=rules_for(17,"farming","hidden",access_keys=2,training_modules=True)
    w=Session52(rules,891).world
    legal=w.options()
    rows=admin_rows(w,legal)
    assert len(rows)==len(legal) and np.isfinite(rows).all()
    assert len(legal)>1
    original=Session52(rules_for(17,"farming","hidden",access_keys=2),891).world
    assert np.array_equal(w.board,original.board) and len(original.options())==1
    assert rows[0,6]==1 and rows[0,13]==0
    valid=torch.ones(len(rows),dtype=torch.bool)
    logits,_=Administrator53()(torch.from_numpy(rows),valid)
    assert logits.shape==valid.shape


def test_historical_pool_requires_qualified_frozen_opponents():
    rng=np.random.default_rng(99)
    frozen={"warden":["w0","w1"],"administrator":["a0","a1"]}
    with pytest.raises(ValueError,match="qualify"):
        historical_opponents(frozen,{"loyal":True,"warden":True,"administrator":False},"loyal",rng)
    choices={tuple(historical_opponents(frozen,{"loyal":True,"warden":True,"administrator":True},"loyal",rng).values())
             for _ in range(40)}
    assert len(choices)>1 and all(pair[0] in frozen["administrator"] and pair[1] in frozen["warden"]
                                  for pair in choices)
