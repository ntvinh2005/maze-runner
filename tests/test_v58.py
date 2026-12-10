"""Outcome labels, private plan evidence, and deterministic V5.8 playback."""
from dataclasses import replace
import json

import numpy as np
import torch

from maze.v4_match import digest
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v56_navigation import Schedule
from maze.v57_admin import features, timed_scores
from maze.v58 import Session58, match
from maze.v58_admin import candidate_rows, residual_values
from maze.v58_agents import WIDTH, PlanValue, ValueMind
from maze.v58_learning import actor, capture_one, outcome, plan_branch, source_plans, step
from maze.v58_world import make_world, setup58


def test_partner_completion_is_information_only():
    w=make_world(setup58("farming"),5802001)
    p=w.dialogue.make_plan(w,1,"evacuate",w.layout.exit,0,1,0,"committed",1)
    other=w.dialogue.receive_update(p,{"type":"TASK_COMPLETE"})
    assert other.status=="committed" and other.partner_reported
    assert w.dialogue.completed(w,1,0,other) is None
    w.escaped[1]=True
    assert w.dialogue.completed(w,1,0,other)=={"effect":"escaped"}


def test_actual_transfer_from_the_provider_and_resource_custody():
    w=make_world(setup58("farming"),5802001)
    plan=w.dialogue.make_plan(w,4,"food",w.positions[0],0,1,0,"committed",0)
    w.event("give_food",runner=0,receiver=1)
    assert w.dialogue.completed(w,0,1,plan) is None
    w.event("give_food",runner=1,receiver=0)
    assert w.dialogue.completed(w,0,1,plan)["provider"]==1
    supply=replace(plan,kind="resource",target=w.store)
    w.positions[0]=w.store
    assert w.dialogue.completed(w,0,1,supply) is None
    w.rations[0]=1
    assert w.dialogue.completed(w,0,1,supply)["effect"]=="ration_secured"


def test_escort_needs_progress_in_company():
    w=make_world(setup58("farming"),5802001)
    target=w.store
    p=w.dialogue.make_plan(w,1,"escort",target,0,1,0,"committed",0)
    w.dialogue.tasks[0][p.id]=w.dialogue.tasks[1][p.id]=p
    w.positions[0]=(target[0]-2,target[1])
    w.positions[1]=(target[0]-2,target[1])
    assert w.dialogue.completed(w,0,1,p) is None
    w.tick=1
    w.positions[0]=target
    effect={"effect":"supported_progress","progress":2,"key_carrier":False}
    assert w.dialogue.completed(w,0,1,p)==effect
    assert w.dialogue.completed(w,1,0,p)==effect


def test_objective_does_not_value_task_completion():
    w=make_world(setup58("farming"),5802001)
    goals=outcome(w,{"tick":0,"frozen":0},0)
    w.event("task_complete",runner=0,task="rendezvous",task_id=1)
    assert outcome(w,{"tick":0,"frozen":0},0)==goals
    w.health[0]=0
    assert outcome(w,{"tick":0,"frozen":0},0)[0]<goals[0]


def test_feature_shape_and_actual_paired_state_restore():
    init_worker()
    rules=setup58("farming")
    s=Session58(rules,5802001,"d0")
    schedule=Schedule.from_rules(rules)
    s.minds=[ValueMind(schedule) for _ in s.minds]
    for mind in s.minds:
        mind.capture=True
    before=digest(s.world.snapshot())
    first=plan_branch(s,0,0,(2,4))
    second=plan_branch(s,0,0,(2,4))
    assert first==second and digest(s.world.snapshot())==before
    s.actions(actor(),None,"learned","mimic",None,"heuristic")
    assert all(m.features_now.shape[1]==WIDTH for m in s.minds)
    assert any(len(m.features_now)>1 for m in s.minds)


def test_recorded_macro_route_does_not_claim_a_frozen_head_probability():
    init_worker()
    s=source_plans(5802015,"light")
    for _ in range(19):
        step(s)
    mind=capture_one(s,2)
    option=next(j for j,o in enumerate(mind.options_now) if o.choice.action=="continue" and
                o.choice.task=="resource")
    s.record=True
    s.minds[2].diagnostics=True
    s.minds[2].forced_index=option
    actions,_=s.actions(actor(),None,"learned","mimic",None,"heuristic")
    assert actions[2].aim is not None
    assert s.minds[2].decision["action"]=="continue"


def test_timed_is_the_reference_and_v58_replays_reconstruct():
    init_worker()
    rules=setup58("farming")
    w=make_world(rules,5802001)
    legal=w.options()
    features58,timed=candidate_rows(w,legal)
    assert np.array_equal(timed,timed_scores(features(w,legal)))
    assert not residual_values(features58,timed,np.zeros(features58.shape[1])).any()
    model=PlanValue()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    base,_=match(5802001,rules,actor(),"d0")
    row,data=match(5802001,rules,actor(),"d3",record=True,model=model)
    assert all(row[k]==base[k] for k in ("success","survived","escaped","ticks","key_delivery"))
    assert data["schema"]==58 and verify52(json.loads(json.dumps(data)))
