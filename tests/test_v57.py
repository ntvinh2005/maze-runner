"""Versioned planning, safe transactions, and browser-compatible recordings."""
import json

import numpy as np
import pytest

from maze.v4_match import digest
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v55 import actor_for
from maze.v5_world import Action
from maze.v57 import match
from maze.v57_admin import features
from maze.v57_world import apply_swaps, make_world, setup57


def speech(w,i,kind,task=None):
    return next(j for j,p in enumerate(w.dialogue.offers(w,i))
                if p.kind==kind and (task is None or p.task==task))


def test_local_plan_and_delayed_acceptance():
    w=make_world(setup57("navigation",dynamic=False),5701103)
    j=speech(w,0,"TASK_PROPOSAL","rendezvous")
    proposal=w.dialogue.offers(w,0)[j]
    peer=proposal.recipient
    w.step5([Action(speak=j) if i==0 else Action() for i in range(len(w.positions))])
    assert [p["status"] for p in w.local[peer]["local_tasks"]]==["incoming"]
    assert [p["status"] for p in w.local[0]["local_tasks"]]==["offered"]
    assert all(not w.local[i]["local_tasks"] for i in range(len(w.positions)) if i not in (0,peer))
    accept=speech(w,peer,"TASK_ACCEPT")
    w.step5([Action(speak=accept) if i==peer else Action() for i in range(len(w.positions))])
    assert [w.local[i]["local_tasks"][0]["status"] for i in (0,peer)]==["committed","committed"]
    assert w.local[peer]["local_tasks"][0]["target"]==proposal.cell
    assert not any(e["kind"]=="task_complete" for e in w.events)


def test_conversations_require_recipients_in_navigable_range():
    w=make_world(setup57("navigation",dynamic=False),5701103)
    w.positions[0]=w.layout.exit
    w.local=w.scan()
    assert not any(p.task for p in w.dialogue.offers(w,0))
    hidden=make_world(setup57("farming",mode="hidden",access_keys=2),5701103)
    assert len(hidden.keys)==2 and hidden.saboteur is not None
    assert all("saboteur" not in view and not view["local_tasks"] for view in hidden.local)


def test_compound_modification_is_atomic_and_charged():
    w=make_world(setup57("navigation",budget=6),5701103)
    old=w.board.copy()
    legal=w.options()
    swap=next(option for option in legal[1:] if len(option)>1)
    assert all(p not in w.occupants() for pair in swap for p in pair)
    assert np.isfinite(features(w,legal)).all()
    w.edit(swap,legal)
    assert np.array_equal(w.board,old)
    for _ in range(w.rules.warning_ticks):
        w.step5([Action()]*5)
    w.advance_admin()
    assert np.array_equal(w.board,apply_swaps(old,swap))
    assert w.budget==6-len(swap)
    assert sum(e["kind"]=="shift" for e in w.events)==len(swap)


def test_occupied_closure_cancels_and_does_not_charge():
    w=make_world(setup57("navigation",budget=8),5701103)
    legal=w.options()
    swap=legal[1]
    old=w.board.copy()
    w.edit(swap,legal)
    for _ in range(w.rules.warning_ticks):
        w.step5([Action()]*5)
    w.positions[0]=swap[0][1]
    w.advance_admin()
    assert np.array_equal(old,w.board)
    assert w.budget==8
    assert w.events[-1]["kind"]=="shift_cancelled"


def test_pending_climb_protects_landing_and_perimeter():
    w=make_world(setup57("farming"),5701103)
    legal=w.options()
    swap=legal[1]
    assert all(w.layout.zones[p]!=0 and w.layout.zones[p]!=255 for pair in swap for p in pair)
    w.climbing[0]=(w.positions[0],swap[0][1],w.tick+3)
    assert w.valid_board(swap,w.time_witness(w.board)) is None


@pytest.mark.parametrize("admin",["static","random"])
def test_real_replay_reconstructs_and_retains_joint_outcomes(admin):
    init_worker()
    seed=5701103
    options=setup57("navigation",mode="hidden",access_keys=2)
    row,data=match(seed,options,actor_for(),runner="scripted57",admin=admin,record=True)
    assert data["schema"]==57 and verify52(json.loads(json.dumps(data)))
    assert row["saboteur_win"]==(row["all_alive"] and row["no_escape"] and row["non_exposure"])
    if admin=="random":
        assert any(e["kind"]=="shift_warning" for e in data["events"])
    assert digest(data["frames"][-1]["state"])==data["digest"]
