from copy import deepcopy
import json

import numpy as np
import pytest
import torch
from torch import nn

from maze.v52_match import Session52, play, setup as scenario, verify52
from maze.v53 import init_worker
from maze.v54 import field_rules, load_actor, run
from maze.v54_learning import gae, head_inputs, option_advantages, sequences, terminal_warden
from maze.v54_strategy import HIDDEN, Mind54, Session54, critic_input
from maze.v54_admin import features


def test_option_durations_and_terminal_bootstrap():
    rewards = [1.,2.,3.,4.]
    values = [0.,0.,0.,0.,0.]
    assert list(option_advantages(rewards,values,[0,3],gamma=.5,lam=1.)) == [3,0]
    assert option_advantages(rewards,values,[0,3],gamma=.5,lam=1.)[0] == pytest.approx(3.25)
    assert option_advantages(rewards,[.1,.2,.3,.4,0.],[0,3],gamma=.5,lam=0.)[0] == pytest.approx(2.7)
    assert gae(rewards,values,gamma=.5,lam=1.).tolist() == pytest.approx([3.25,4.5,5.,4.])


@pytest.mark.parametrize("escapes",range(6))
def test_warden_survival_has_priority_over_every_escape_count(escapes):
    alive = dict(survived=5,escaped=escapes,exposed=True,saboteur_win=False)
    dead = dict(survived=4,escaped=0,exposed=False,saboteur_win=False)
    win = dict(survived=5,escaped=0,exposed=False,saboteur_win=True)
    assert terminal_warden(dead)<terminal_warden(alive)<terminal_warden(win)


def test_baseline_action_replay_is_unchanged_and_verifiable():
    init_worker()
    rules = field_rules("farming")
    baseline = load_actor("a0")
    row,original,_ = play(rules,5_842_017,"learned",model=baseline,record=True)
    annotated,recording,_ = run(rules,5_842_017,"a0",baseline,record=True)
    assert row=={k:annotated[k] for k in row}
    assert all(a["actions"]==b["actions"] for a,b in zip(original["frames"],recording["frames"]))
    assert verify52(json.loads(json.dumps(recording)))


def test_commitment_interrupts_and_recurrent_memory_is_independent():
    init_worker()
    rules=field_rules("farming")
    seed=5_842_001
    original = Session54(rules,seed,"a3",frames=True)
    actor=load_actor("a3")
    assert original.minds[0].hidden.shape == (HIDDEN,)
    assert original.minds[0].hidden.data_ptr()!=original.minds[1].hidden.data_ptr()
    original.minds[0].hidden.add_(1.)
    assert torch.count_nonzero(original.minds[1].hidden)==0
    assert torch.count_nonzero(Session54(rules,seed,"a3").minds[0].hidden)==0
    _,recording,_=run(rules,seed,"a3",actor,record=True)
    details=[d for f in recording["frames"] for d in f["strategy54"] if d is not None]
    assert any(not d["decision"] and d["reason"]=="continue" for d in details)
    assert all(d["decision"] for d in details if d["reason"] in ("critical-needs","blocked","danger","timeout"))


def test_recurrent_replay_recovers_behavior_probabilities_and_gradients():
    init_worker()
    actor=load_actor("a3")
    # Move residual off zero to make this sensitive to incorrect hidden-state restoration.
    with torch.no_grad():
        actor.prior.weight.add_(.01)
    critic=nn.Linear(14,1)
    _,_,episode=run(field_rules("strong-night"),5_842_012,"a3",actor,learning=True)
    chunks=sequences([episode],critic,np.random.default_rng(4),span=9,cap=110)
    heads,labels,_,flat,_=head_inputs(actor,chunks)
    p,s,t=[torch.distributions.Categorical(logits=h).log_prob(j) for h,j in zip(heads,labels)]
    for i,row in enumerate(flat):
        entry,fresh,old_goal,old_tactical,_=row[0]
        if fresh:
            assert float(p[i].detach())==pytest.approx(old_goal,abs=3e-5)
        assert float((s[i]+t[i]*entry[11]).detach())==pytest.approx(old_tactical,abs=3e-5)
    p.mean().backward()
    assert torch.count_nonzero(actor.memory.weight_hh.grad)>0


def test_critic_information_does_not_change_actor_inputs():
    init_worker()
    session = Session54(field_rules("strong-night"),5_842_002,"a3")
    w = session.world
    other=deepcopy(session)
    other.world.energy[-1]=0.
    assert np.any(critic_input(w)!=critic_input(other.world))
    actor=load_actor("a3")
    i=0
    offers=w.dialogue.offers(w,i)
    args=(w.local[i],offers,w.tools(i),[],actor,None,np.random.default_rng(4))
    before,*_=Mind54("a3").decide(*args)
    after,*_=Mind54("a3").decide(other.world.local[i],offers,w.tools(i),[],actor,None,np.random.default_rng(4))
    assert before==after


def test_two_key_administrator_ranking_never_uses_roles_or_actor_state():
    rules=scenario(17,"farming","hidden",economy="balanced",access_keys=2,training_modules=True)
    session=Session52(rules,5_845_000)
    world=session.world
    options=world.options()
    assert len(options)>1
    before=features(world,options)
    altered=deepcopy(world)
    altered.saboteur=(altered.saboteur+1)%len(altered.positions)
    altered.energy[0]=0.
    altered.satiety[1]=0.
    assert np.array_equal(before,features(altered,options))
    assert np.isfinite(before).all()
    assert np.all(before[0,-9:]==0)
