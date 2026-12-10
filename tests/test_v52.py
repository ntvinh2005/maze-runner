"""V5.2 mechanics and information boundaries."""
import json

import pytest

from maze.v52_match import play,setup as rules_for,verify52
from maze.v52_world import World52
from maze.v5_world import Action
from maze.world import MOVES


def fresh(preset="farming",**kwargs):
    return World52(rules_for(17,preset,**kwargs),8104)


def step(w,i=0,kind="none",target=None,move=0):
    actions=[Action() for _ in w.positions]
    actions[i]=Action(move=move,tool=w.tools(i).index((kind,target)))
    w.step5(actions)


def test_exhaustion_blocks_movement_and_rest_recovers():
    w=fresh(initial_energy=0)
    p=w.positions[0]
    q=w.store
    movement=MOVES.index((q[0]-p[0],q[1]-p[1]))
    step(w,move=movement)
    assert w.positions[0]==p and w.exhausted[0]
    step(w,kind="rest")
    for _ in range(6):
        step(w)
    assert not w.exhausted[0] and w.energy[0]>=10
    assert w.metrics["rest_ticks"]==7
    step(w,kind="wake")
    step(w,move=movement)
    assert w.positions[0]==q


def test_starvation_recovery_with_real_food_and_no_double_consumption():
    w=fresh(initial_satiety=0)
    w.positions[0]=w.store
    stock=w.food
    step(w,kind="eat_store")
    assert w.food==stock-1 and w.satiety[0]>40 and not w.starved[0]
    w.tick=w.rules.ticks-1
    step(w)
    assert w.food==stock-1 and w.metrics["food_consumed"]==1


def test_sleep_recovers_and_costs_time_and_satiety():
    w=fresh(initial_energy=20,initial_satiety=70)
    w.positions[0]=w.beds[0]
    step(w,kind="sleep",move=1)
    initial=w.energy[0]
    sat=w.satiety[0]
    for _ in range(4):
        step(w,move=2)
    assert w.positions[0]==w.beds[0] and w.activity[0]=="sleep"
    assert w.energy[0]==pytest.approx(initial+4*w.rules.sleep_recovery)
    assert w.satiety[0]==pytest.approx(sat-4*w.rules.sleep_hunger)
    step(w,kind="wake")
    assert w.activity[0]=="awake"


def test_ration_conservation_and_proximity():
    w=fresh()
    w.positions[0]=w.store
    w.positions[1]=w.store
    stock=w.food
    step(w,kind="pack")
    assert w.food+w.rations[0]==stock and ("pack",None) not in w.tools(0)
    step(w,kind="give_food",target=1)
    assert w.rations[:2]==[0,1] and w.metrics["food_transfers"]==1
    step(w,1,"eat_ration")
    assert w.food+sum(w.rations)+w.metrics["food_consumed"]==stock
    assert ("give_food",1) not in w.tools(0)


def test_crop_tending_advances_growth_and_harvest_is_single_use():
    w=fresh(growth=10)
    crop=w.crops[0]
    w.positions[0]=crop.cell
    seed=w.seeds
    step(w,kind="plant",target=0)
    assert w.seeds==seed-1 and crop.status in ("planted","growing")
    previous=crop.age
    step(w,kind="tend",target=0)
    assert crop.age==previous+1+w.rules.tending_bonus
    while crop.status!="ready":
        step(w,kind="tend",target=0)
    old=w.food
    step(w,kind="harvest",target=0)
    assert crop.status=="harvested" and w.food==old+w.rules.crop_yield and w.seeds==seed
    assert ("harvest",0) not in w.tools(0)


def test_stock_cap_and_renewable_crops():
    w=fresh(growth=1,initial_food=12)
    w.positions[0]=w.crops[0].cell
    step(w,kind="plant",target=0)
    step(w,kind="harvest",target=0)
    assert w.food==12 and w.metrics["food_produced"]==0
    assert w.metrics["food_wasted"]==2 and w.crops[0].status=="harvested"
    assert ("plant",0) in w.tools(0)


def test_explicit_unlock_and_final_faction_objectives():
    w=fresh(mode="hidden")
    w.carrier=w.saboteur
    w.key=None
    w.custody_start=0
    w.positions[w.carrier]=w.layout.exit
    step(w)
    assert not w.opened and w.results()["saboteur_win"]
    step(w,w.carrier,"unlock_exit")
    assert w.opened and not w.results()["saboteur_win"] and w.results()["all_alive"]
    w.health[w.loyal[0]]=0
    assert w.saboteur_reward()<-2


def test_end_of_match_has_final_ballot_and_role_never_in_view():
    w=fresh(mode="hidden")
    w.tick=w.rules.horizon-1
    step(w)
    assert w.done and any(e["kind"]=="ballot" for e in w.events)
    assert all("saboteur" not in v and "loyal" not in v for v in w.local if v)
    assert w.results()["abstentions"]==len(w.loyal)==4
    w=fresh(mode="hidden")
    w.escaped[w.loyal[0]]=True
    for i in w.loyal[1:]:
        w.positions[i]=w.layout.exit
    w.opened=True
    step(w)
    assert w.done and any(e["kind"]=="final_hearing" for e in w.events)


def test_strong_night_spawns_and_withdraws():
    w=fresh(preset="strong-night")
    assert len(w.creatures)==1
    w.tick=w.rules.daylight-1
    step(w)
    assert w.night and len(w.creatures)==5
    beast=next(b for b in w.creatures if b.nocturnal)
    assert w.creature_timing(beast)==(6,11,2,1)
    w.tick=w.rules.ticks-1
    step(w)
    assert not w.night and len(w.creatures)==1


def test_deterministic_survival_replay_and_tamper_detection():
    _,replay,_=play(rules_for(13,"farming",days=1),8119,record=True)
    data=json.loads(json.dumps(replay))
    assert verify52(data)
    data["frames"][-1]["state"]["food"]+=1
    with pytest.raises(ValueError,match="mismatch"):
        verify52(data)
