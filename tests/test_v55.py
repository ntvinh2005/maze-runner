import json
from copy import deepcopy

import numpy as np
import torch

from maze.v4_layout import flood
from maze.v5_world import Action
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v55 import actor_for
from maze.v55_bank import fingerprint, prefix, resume_state
from maze.v55_match import EvacuationMind, Session55, rules_for, run
from maze.v55_train import mission_reward
from maze.v55_world import make_world


def candidate(w,i,kind,*,reply=False):
    return next(p for p in w.dialogue.offers(w,i) if p.kind==kind and (not reply or p.reply is not None))


def test_post_open_questions_persistent_remembered_replies_and_delivery():
    w=make_world(rules_for("b2","farming"),5_861_002)
    d=w.dialogue
    w.opened=True
    assert candidate(w,0,"REQUEST_INFORMATION").kind=="REQUEST_INFORMATION"
    w.positions[1]=w.positions[0]
    d.notice(1,"EXIT_FOUND",w.layout.exit,0)
    w.tick=90
    d.send(w,0,candidate(w,0,"REQUEST_INFORMATION"))
    d.deliver(w)
    assert not d.arrivals[1]
    w.tick=91
    d.deliver(w)
    answer=candidate(w,1,"EXIT_FOUND",reply=True)
    assert answer.recipient==0 and answer.reply==1 and answer.observed==0
    d.send(w,1,answer)
    w.tick=92
    d.deliver(w)
    assert d.exit_known(0)
    w.tick=250
    assert candidate(w,0,"EXIT_FOUND").observed==0
    assert all(p.kind!="REQUEST_INFORMATION" for p in d.offers(w,0))


def test_relay_preserves_origin_root_and_age_over_multiple_local_hops():
    w=make_world(rules_for("b2","farming",25),5_861_003)
    cells=sorted(flood(w.board,w.positions[0]))
    reach=lambda p:w.dialogue.reach(w,p,w.rules.speech_range)
    a,b,c,d=next((a,b,c,d) for a in cells for b in sorted(reach(a)-{a})
                 for c in sorted(reach(b)-reach(a)) for d in sorted(reach(c)-reach(a)-reach(b)))
    w.positions[:4]=a,b,c,d
    w.positions[4]=a
    radio=w.dialogue
    radio.notice(0,"EXIT_UNLOCKED",w.layout.exit,0)
    for i in range(3):
        p=candidate(w,i,"EXIT_UNLOCKED")
        radio.send(w,i,p)
        w.tick+=w.rules.delivery_delay
        radio.deliver(w)
        received=radio.arrivals[i+1][0]
        assert (received["origin"],received["root"],received["hops"],received["observed"])==(0,1,i,0)
        if i<2:
            assert not radio.arrivals[i+2]
    assert not radio.arrivals[0]
    p=candidate(w,3,"EXIT_UNLOCKED")
    assert p.hops==3
    radio.send(w,3,p)
    w.tick+=w.rules.delivery_delay
    radio.deliver(w)
    assert not any(radio.arrivals)


def test_report_only_investigates_real_known_floor_and_survives_ttl():
    w=make_world(rules_for("b2","farming",31),5_861_007)
    m=EvacuationMind("b2")
    v=deepcopy(w.local[0])
    p=w.positions[0]
    delta=(w.layout.exit[0]-p[0],w.layout.exit[1]-p[1])
    v["unlocked"]=True
    v["social"]=[dict(type="EXIT_UNLOCKED",cell=delta,origin=1,observed=0,received=0,id=4,runner=1)]
    m.ingest(v)
    assert delta not in m.cells
    proposals=m.goals5(v,{})
    exit_goal=next(goal for goal in proposals if goal.kind=="exit")
    assert exit_goal.target!=delta
    assert all(q in m.cells and not m.cells[q].wall for q in exit_goal.route)
    v.update(tick=200,social=[])
    m.ingest(v)
    assert delta in m.exit_information and delta not in m.cells


def test_explicit_exit_stays_open_and_carrier_remains_until_leaving():
    for mode in ("b2","b3"):
        w=make_world(rules_for(mode,"farming"),5_861_011)
        w.positions[0]=w.layout.exit
        w.key,w.carrier=None,0
        w.local=w.scan()
        pick=lambda kind:next(i for i,(name,_) in enumerate(w.tools(0)) if name==kind)
        w.step5([Action(tool=pick("unlock_exit"))]+[Action()]*4)
        assert w.opened
        assert w.active(0)==(mode=="b3")
        if mode=="b3":
            assert any(p.kind=="EXIT_UNLOCKED" for p in w.dialogue.offers(w,0))
            w.step5([Action(tool=pick("leave_maze"))]+[Action()]*4)
            assert w.escaped[0] and w.opened
            assert all(kind!="leave_maze" for kind,_ in w.tools(1))
            w.positions[1]=w.layout.exit
            assert not w.has_key(1)
            leave=next(i for i,(name,_) in enumerate(w.tools(1)) if name=="leave_maze")
            w.step5([Action(),Action(tool=leave),Action(),Action(),Action()])
            assert w.escaped[1] and w.opened


def test_local_request_cannot_cross_closed_gate():
    w=make_world(rules_for("b2","farming"),5_861_014)
    inside,outside=next(iter(w.gate_edges))
    if not w.home(inside):
        inside,outside=outside,inside
    w.positions[0],w.positions[1]=inside,outside
    w.tick=w.rules.daylight
    d=w.dialogue
    d.send(w,0,candidate(w,0,"REQUEST_INFORMATION"))
    w.tick+=w.rules.delivery_delay
    d.deliver(w)
    assert not d.arrivals[1]


def test_follow_request_adds_optional_rendezvous_goal():
    w=make_world(rules_for("b2","farming"),5_861_018)
    mind=EvacuationMind("b2")
    v=deepcopy(w.local[0])
    v["team"]=[]
    mind.ingest(v)
    reachable,_=mind.path_tree({},v)
    rendezvous=next(p for p in reachable if p!=mind.position)
    v["social"]=[dict(type="FOLLOW_REQUEST",cell=rendezvous,origin=1,observed=0,received=0,id=2,runner=1)]
    mind.ingest(v)
    goals=mind.goals5(v,{})
    assert any(g.kind=="team" and g.target==rendezvous for g in goals)
    assert any(g.kind=="wait" for g in goals)


def test_portable_bank_restores_private_state_and_rng_without_aliasing():
    init_worker()
    record=prefix(5_843_506,"b2","strong-night","a0")
    state=record["states"][0]
    s=resume_state(record,state)
    copy=resume_state(record,state)
    assert fingerprint(s)==fingerprint(copy)==state["state"]
    s.world.energy[0]=7
    assert fingerprint(s)!=fingerprint(copy)
    assert s.rng[0].integers(2**30)==copy.rng[0].integers(2**30)


def test_explicit_and_legacy_recordings_can_share_the_workbench_verifier():
    init_worker()
    model=actor_for()
    for mode in ("b0","b3"):
        _,replay,_=run(mode,rules_for(mode),5_843_506,model,record=True)
        assert verify52(json.loads(json.dumps(replay)))


def test_mission_auxiliary_is_bounded_and_requires_outcomes():
    speech=dict(kind="speech_delivered",type="EXIT_FOUND",receiver=1)
    request=dict(kind="speech",type="REQUEST_INFORMATION",runner=0)
    before=[[speech,request,speech],[]]
    silent=mission_reward({"success":False},[[],[]],5)
    assert np.array_equal(mission_reward({"success":False},before,5),silent)
    helped=[[speech,request,speech],[{"kind":"escape","runner":1}]]
    without=[[request],[{"kind":"escape","runner":1}]]
    assert mission_reward({"success":False},helped,5)[0]-mission_reward({"success":False},without,5)[0] < .016
    assert torch.isfinite(torch.from_numpy(mission_reward({"success":True},helped,5))).all()
