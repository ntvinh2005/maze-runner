"""Decentralized skills, independent strata and backward-compatible replays."""
from dataclasses import replace
from itertools import product
import json

import numpy as np
import torch

from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v5_world import Action
from maze.v58_learning import actor
from maze.v581 import match, setup_arm
from maze.v581_agents import INPUTS, SkillValue
from maze.v581_bank import PRESETS, SPLITS, SKILLS, candidate_view, force_once, manifest, new_session, step
from maze.v581_train import target
from maze.v581_world import make_world


def test_parent_ids_splits_and_presets_are_independently_stratified():
    jobs=manifest(4)
    assert len({j["seed"] for j in jobs})==len(jobs)
    assert set((j["split"],j["preset"],j["skill"]) for j in jobs)==set(product(SPLITS,PRESETS,SKILLS))
    for split,preset,skill in product(SPLITS,PRESETS,SKILLS):
        ids=[j["seed"] for j in jobs if (j["split"],j["preset"],j["skill"])==(split,preset,skill)]
        assert all(SPLITS[split]<=i<SPLITS[split]+2200 for i in ids)
    assert len({j["seed"]%3 for j in jobs if j["split"]=="dev" and j["preset"]=="light"})>1


def test_both_arms_must_finish_to_get_a_terminal_label():
    a=[[0,0,0,0,None],[0,0,0,0,None],[0,0,0,0,None]]
    b=[[0,0,0,0,None],[0,0,0,0,None],[0,0,0,0,1.8]]
    values,seen=target({"branches":[{"values":a},{"values":b}]})
    assert not seen.any()
    assert not values[:,4].any()
    a[-1][-1]=0.
    values,seen=target({"branches":[{"values":a},{"values":b}]})
    assert seen.all() and np.isclose(values[1,4],1.8)


def test_personal_pack_is_a_legal_independent_action():
    init_worker()
    j=next(j for j in manifest(1) if j["skill"]=="prepare" and j["preset"]=="farming")
    s=new_session(j)
    w=s.world
    w.positions[0]=w.store
    w.local=w.scan()
    player=candidate_view(s,0)
    assert player.features_now.shape[1]==INPUTS
    option=next(o for o in player.options_now if o.choice.action=="pack")
    assert option.task_id is None and option.choice.peer is None
    initial=w.food
    force_once(s,0,("pack","personal",w.store,None,None))
    assert w.rations[0] and w.food==initial-1
    assert not w.dialogue.tasks[0]
    step(s)


def test_gifted_ration_provenance_is_own_observation():
    w=make_world(setup_arm("e6","farming"),5811098)
    w.positions[0]=w.store
    w.positions[1]=w.store
    w.rations[0]=1
    w.local=w.scan()
    menu=w.tools(0)
    actions=[Action() for _ in w.positions]
    actions[0]=Action(tool=menu.index(("give_food",1)))
    w.step5(actions)
    assert w.local[1]["needs"]["received_ration"]
    assert all(not w.local[i]["needs"]["received_ration"] for i in range(len(w.positions)) if i!=1)
    actions=[Action() for _ in w.positions]
    actions[1]=Action(tool=w.tools(1).index(("eat_ration",None)))
    w.step5(actions)
    assert not w.local[1]["needs"]["received_ration"]


def test_key_escort_only_offered_to_personally_discovered_exit():
    w=make_world(setup_arm("e6","farming"),5811098)
    w.key=None
    w.carrier=0
    w.local=w.scan()
    assert not any(p.task=="escort" and p.kind=="TASK_PROPOSAL" for p in w.dialogue.offers(w,0))
    initial=w.positions[0]
    w.positions[0]=w.layout.exit
    w.local=w.scan()
    w.positions[0]=initial
    w.local=w.scan()
    choices=[p for p in w.dialogue.offers(w,0) if p.task=="escort" and p.kind=="TASK_PROPOSAL"]
    assert choices and all(p.cell==w.layout.exit for p in choices)


def test_integrated_abstention_retains_c2_and_replay():
    init_worker()
    rules=replace(setup_arm("e6","farming"),budget=3)
    model=SkillValue()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    ref,_=match(5811098,rules,actor(),"e0")
    row,replay=match(5811098,rules,actor(),"e6",record=True,model=model)
    assert all(row[k]==ref[k] for k in ("success","ticks","escaped","survived","key_delivery"))
    assert replay["schema"]==581 and verify52(json.loads(json.dumps(replay)))
