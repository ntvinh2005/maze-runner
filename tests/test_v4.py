from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from maze.strategic import Strategy
from maze.v4_agents import Mind4, load_v4
from maze.v4_layout import earliest, floor, flood, neighbors
from maze.v4_match import admin_features, run, verify4
from maze.v4_world import Creature, Rules4, World4
from maze.world import MOVES


def wait(world, count=1):
    for _ in range(count):
        world.step([0]*4,[("",(0,0))]*4)


@pytest.fixture
def calm():
    return Rules4(size=25, day_creatures=0, night_creatures=0)


def move_from(a,b):
    return MOVES.index((b[0]-a[0],b[1]-a[1]))


def test_round_layout_sectors_and_witness(calm):
    for size in (25,31):
        for seed in range(8):
            w = World4(replace(calm,size=size),seed)
            repeated = World4(w.rules,seed)
            assert np.array_equal(w.board,repeated.board)
            assert w.layout.key!=w.layout.exit
            assert w.layout.zones[w.layout.key]>=3
            assert w.layout.zones[w.layout.exit]>=3
            assert set(w.layout.zones[w.board>0])==set(range(11))
            assert not w.board[w.layout.zones==255].any()
            assert (w.layout.zones==0).sum()==25
            assert all(w.home(p) and floor(w.board,p) for p in w.positions)
            assert len(flood(w.board,w.positions[0]))==w.board.sum()
            assert w.time_witness(w.board)<w.rules.horizon
            entrances = {frozenset((p,q)) for y,x in np.argwhere(w.layout.zones==0) for p in [(y,x)]
                         for q in neighbors(p) if floor(w.board,q) and not w.home(q)}
            assert entrances==w.gate_edges


def test_sunset_ordering_and_temporal_crossing(calm):
    w = World4(calm,7)
    a,b = w.layout.gates[0]
    w.tick = w.rules.daylight-1
    w.positions[0] = b
    others = [0,0,0]
    w.step([move_from(b,a),*others],[("",(0,0))]*4)
    assert w.positions[0]==a and w.night and w.snapshot()["gates"]
    arrivals,_ = earliest(w.board,a,w.tick,w.rules,w.gate_edges,b)
    assert arrivals[b]==w.rules.ticks+1
    w.step([move_from(a,b),*others],[("",(0,0))]*4)
    assert w.positions[0]==a
    assert floor(w.board,a) and floor(w.board,b)
    wait(w,w.rules.ticks-w.tick)
    w.step([move_from(a,b),*others],[("",(0,0))]*4)
    assert w.positions[0]==b and not w.night


def test_key_requires_carrier_contact_and_no_implicit_escape(calm):
    w = World4(calm,7)
    w.positions[0]=w.key
    w.positions[1]=w.layout.exit
    wait(w)
    assert w.carrier==0 and w.key is None and not w.opened and not any(w.escaped)
    w.positions[0]=w.layout.exit
    wait(w)
    assert w.opened and w.escaped[:2]==[True,True] and not w.done
    w.positions[2:]=[w.layout.exit]*2
    wait(w)
    assert w.done and all(w.escaped)
    assert any(e["kind"]=="team_escape" for e in w.events)


def test_creature_chase_search_and_drop(calm):
    w = World4(calm,7)
    a,b = w.layout.gates[0]
    w.positions[0] = b
    beast = Creature(0,b,False)
    w.creatures = [beast]
    w.carrier,w.key,w.health[0]=0,None,1
    wait(w)
    assert not w.active(0) and w.carrier is None and w.key==b
    assert any(e["kind"]=="detect" for e in w.events)
    assert any(e["kind"]=="key_drop" for e in w.events)
    wait(w)
    assert beast.state=="search"
    wait(w,9)
    assert not w.home(beast.pos) and floor(w.board,beast.pos)
    assert beast.state=="patrol"
    w.creatures=[]
    w.positions[1]=b
    wait(w)
    assert w.carrier==1


def test_ray_and_creature_cannot_enter_glade(calm):
    w = World4(calm,9)
    a,b = w.layout.gates[0]
    assert w.vision(b,a,5)
    assert not w.edge(b,a,creature=True)
    w.tick = w.rules.daylight
    assert not w.vision(b,a,5)
    w.tick = 0
    y,x = b
    blocked = next((p for p in neighbors(b) if not floor(w.board,p)),None)
    assert blocked is not None and not w.vision(b,blocked,5)


def test_creature_moves_from_detection_to_chase(calm):
    w = World4(calm,9)
    b,p = next((a,b) for y,x in np.argwhere(w.board) for a in [(int(y),int(x))]
               for b in neighbors(a) if floor(w.board,b) and not w.home(a) and not w.home(b)
               and w.vision(a,b,5))
    w.positions[0] = p
    beast = Creature(0,b,False)
    w.creatures = [beast]
    wait(w)
    assert beast.state=="detect" and beast.target==0 and beast.pos==b
    wait(w)
    assert beast.state=="chase" and beast.pos==p
    assert w.health[0]==1


def test_food_preserves_bounded_stock_and_exposes_shortage(calm):
    w = World4(replace(calm,food=True),5)
    w.food = 0
    w.tick = w.rules.ticks-1
    w.health[0] = 1
    wait(w)
    assert w.food==0 and w.hungry and w.health[0]==1
    assert w.view(0)["hunger"]
    w.tick = 2*w.rules.ticks-1
    w.food = 12
    wait(w)
    assert w.food==8 and not w.hungry and w.health[0]==w.rules.health
    assert w.events[-1]["box"]


def test_edits_preserve_protected_state_and_timely_witness(calm):
    w = World4(calm,5)
    doors = w.gate_edges
    legal = w.options()
    assert len(legal)>1 and legal[0] is None
    features = admin_features(w,legal)
    assert features.shape==(len(legal),41) and np.isfinite(features).all()
    with pytest.raises(ValueError,match="Illegal"):
        w.edit((legal[1][0],w.positions[0]),legal)
    a,b=legal[1]
    w.edit((a,b),legal)
    assert not w.board[b] and w.board[a] and w.budget==calm.budget-1
    assert w.gate_edges==doors and w.time_witness(w.board)<=w.rules.horizon
    assert not set((a,b)) & w.protected
    w.budget=0
    assert w.options()==[None]


def test_radio_next_observation_accounting_for_receiver_movement(calm):
    w = World4(calm,5)
    w.positions[:3]=[(12,12),(12,13),(12,16)]
    messages = [("intent",(12,14)),("",(0,0)),("",(0,0)),("",(0,0))]
    assert not w.view(1)["reports"]
    w.step([0,4,0,0],messages)
    report = w.view(1)["reports"][0]
    assert report.kind=="intent" and report.sender==0 and report.tick==0 and report.cell==(0,2)
    assert not w.view(2)["reports"]
    wait(w)
    assert not w.view(1)["reports"]


def test_actor_knows_only_observed_or_delivered_locations(calm):
    w = World4(calm,5)
    mind=Mind4()
    view=w.view(0)
    view["scheduled"]=True
    mind.ingest(view)
    goals=mind.candidates(view,{})
    assert all(g.kind not in ("key","exit") for g in goals)
    assert w.layout.exit not in [p for p,(_,feature) in view["tiles"].items() if feature=="exit"]
    memory=Mind4()
    assert not memory.cells
    w.positions[0]=w.key
    mind.ingest(w.view(0))
    assert any(c.feature=="key" for c in mind.cells.values())


def test_policy_checkpoint_and_recording_round_trip(calm,tmp_path):
    model=Strategy()
    file=tmp_path/"v4.pt"
    torch.save(dict(world_version=4,model=model.state_dict()),file)
    model=load_v4(file)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    torch.save(dict(model=model.state_dict()),file)
    with pytest.raises(ValueError):
        load_v4(file)
    _,recording,_=run(calm,13,"witness","random",record=True)
    encoded=json.loads(json.dumps(recording))
    assert verify4(encoded)
    assert encoded["outcome"]["success"]
    encoded["frames"][0]["state"]["positions"][0]=[0,0]
    with pytest.raises(ValueError,match="Simulation mismatch"):
        verify4(encoded)
