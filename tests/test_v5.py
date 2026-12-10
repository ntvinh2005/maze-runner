from dataclasses import replace
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from maze.v4_layout import floor,neighbors
from maze.v5 import train_update
from maze.v5_agents import Mind5,Policy5
from maze.v5_bench import information_fixture
from maze.v5_match import play,setup as rules_for,verify5
from maze.v5_world import Action,World5
from maze.v4_world import Creature,manhattan
from maze.world import MOVES


def quiet(world,actions=None):
    world.step5(actions or [Action() for _ in world.positions])


def direction(a,b):
    return MOVES.index((b[0]-a[0],b[1]-a[1]))


def world(mode="specialized",**kw):
    return World5(rules_for(17,mode,difficulty="calm",**kw),8104)


def test_population_and_role_assignment_independence():
    four,five = world("classic"),world("hidden")
    assert len(four.positions)==len(four.health)==len(four.escaped)==4
    assert len(set(five.positions))==len(five.cooldowns)==len(five.local)==5
    assert len(five.loyal)==4 and four.saboteur is None
    seen = set()
    for seed in range(15):
        hidden = World5(five.rules,seed)
        all_loyal = World5(replace(five.rules,mode="specialized"),seed)
        r = hidden.saboteur
        seen.add(r)
        assert hidden.capabilities==all_loyal.capabilities
        assert hidden.positions==all_loyal.positions
        assert hidden.view(r)==all_loyal.view(r)
        assert all(hidden.view(i)==all_loyal.view(i) for i in range(5))
    assert len(seen)>=4


def test_faction_objectives_and_formal_hearing():
    w = world("hidden")
    assert w.results()["saboteur_win"]
    w.health[w.loyal[0]]=0
    assert not w.results()["saboteur_win"] and w.saboteur_reward() < -2
    w.health[w.loyal[0]]=2
    w.escaped[w.loyal[0]]=True
    assert w.results()["all_alive"] and not w.results()["no_escape"] and not w.results()["saboteur_win"]
    w.escaped[w.loyal[0]]=False
    w.tick = w.rules.ticks
    actions = [Action() for _ in w.positions]
    for i in w.loyal[:2]:
        w.met[i].add(w.saboteur)
        actions[i] = Action(vote=w.saboteur)
    quiet(w,actions)
    assert w.exposed and w.results()["correct_votes"]==2
    assert not w.results()["saboteur_win"] and w.results()["no_escape"]
    for i in w.loyal:
        w.escaped[i]=True
    assert w.results()["success"] and not w.results()["administrator_win"] and not w.results()["all_escaped"]


def test_custody_release_and_transfer():
    w = world("hidden",custody=5,reclaim=7)
    i,j = w.saboteur,w.loyal[0]
    w.positions[i] = w.key
    quiet(w)
    assert w.carrier==i
    for _ in range(4):
        quiet(w)
    assert w.carrier is None
    quiet(w)
    assert w.carrier is None and w.previous_custodian==i
    w.positions[j] = w.key
    quiet(w)
    assert w.carrier==j and not w.opened
    k = next(k for k in w.loyal if k!=j)
    w.positions[k] = w.positions[j]
    actions = [Action() for _ in w.positions]
    actions[j] = Action(tool=w.tools(j).index(("offer",k)))
    quiet(w,actions)
    actions = [Action() for _ in w.positions]
    actions[k] = Action(tool=w.tools(k).index(("accept",j)))
    quiet(w,actions)
    assert w.carrier==k and w.key is None and not w.opened


def test_sprint_respects_last_gate_and_intermediate_creature():
    w = world()
    i=w.capabilities.index("sprinter")
    a,b=w.layout.gates[0]
    towards=direction(b,a)
    w.positions[i]=b
    w.tick=47
    actions=[Action() for _ in w.positions]
    actions[i]=Action(move=towards,boost=towards)
    quiet(w,actions)
    assert w.home(w.positions[i]) and w.night
    assert any(e["kind"]=="sprint" for e in w.events)
    w.tick=50
    w.positions[i]=b
    quiet(w,actions)
    assert w.positions[i]==b
    w.tick=2
    start,next_cell,end = next((a,b,c) for a in w.visited[i]|set(w.layout.starts) for b in neighbors(a)
                              for c in neighbors(b) if c!=a and floor(w.board,b) and floor(w.board,c))
    w.positions[i]=start
    w.creatures=[Creature(0,next_cell,False)]
    actions[i]=Action(move=direction(start,next_cell),boost=direction(next_cell,end))
    quiet(w,actions)
    assert w.health[i]==1 and w.positions[i]==next_cell


def test_guardian_hold_requires_proximity_and_protects_an_occupant():
    w = world()
    guardian = w.capabilities.index("guardian")
    ally = next(i for i in w.loyal if i!=guardian)
    a,b = w.layout.gates[0]
    q = next(p for p in neighbors(b) if p!=a and floor(w.board,p))
    w.positions[guardian],w.positions[ally]=b,q
    w.creatures=[Creature(0,q,False)]
    assert w.health[guardian]==3
    control = deepcopy(w)
    quiet(control)
    assert control.health[ally]==1
    actions = [Action() for _ in w.positions]
    actions[guardian] = Action(tool=w.tools(guardian).index(("hold",0)))
    quiet(w,actions)
    assert w.creatures[0].pos==q and w.health[ally]==2
    assert not w.creature_free(w.creatures[0]) and w.cooldowns[guardian]==10
    assert ("hold",0) not in w.tools(guardian)
    for _ in range(3):
        quiet(w)
    assert w.creature_free(w.creatures[0])


def test_climb_uses_permanent_designated_edge():
    w = world()
    i=w.capabilities.index("climber")
    a,wall,b=w.climbs[0]
    assert not floor(w.board,wall) and {a,wall,b} <= w.protected
    assert not (set((a,wall,b)) & set(w.layout.slots))
    w.positions[i]=a
    j=(i+1)%5
    w.positions[j]=a
    assert all(k!="climb" for k,_ in w.tools(j))
    actions=[Action() for _ in w.positions]
    actions[i]=Action(tool=w.tools(i).index(("climb",b)))
    quiet(w,actions)
    quiet(w)
    assert w.positions[i]==a and w.climbing[i]
    quiet(w)
    assert w.positions[i]==b and not w.climbing[i]
    assert not w.home(b)


@pytest.mark.parametrize("start_tick,next_phase", [(0,48),(47,48),(48,72)])
def test_climb_allowance_resets_at_dusk_and_dawn(start_tick,next_phase):
    w = world()
    i = w.capabilities.index("climber")
    a,_,b = w.climbs[0]
    w.positions[i] = a
    w.tick = start_tick
    actions = [Action() for _ in w.positions]
    actions[i] = Action(tool=w.tools(i).index(("climb",b)))
    quiet(w,actions)
    quiet(w)
    quiet(w)
    assert w.positions[i]==b
    if w.tick<next_phase:
        assert ("climb",a) not in w.tools(i)
        assert w.snapshot()["climbs_left"][i]==0
        reverse = [Action() for _ in w.positions]
        reverse[i] = Action(tool=1)
        with pytest.raises(ValueError,match="Illegal"):
            quiet(w,reverse)
        while w.tick<next_phase:
            quiet(w)
    assert ("climb",a) in w.tools(i)
    assert w.snapshot()["climbs_left"][i]==1


def test_sentinel_seeded_false_alarm_miss_and_scout_occlusion():
    w = world(sensor_false=1,sensor_true=0)
    i=w.capabilities.index("sentinel")
    w.tick=w.rules.sensor_interval
    w.sensor()
    assert w.warning[i] and w.warnings[i]==(w.tick,True,False)
    w.creatures=[Creature(0,w.positions[i],False)]
    w.sensor()
    assert not w.warning[i] and w.warnings[i]==(w.tick,False,True)
    scout=w.capabilities.index("scout")
    assert len(w.view(scout)["tiles"])>len(w.view(i)["tiles"])
    a,b=w.layout.gates[0]
    w.tick=w.rules.daylight
    w.positions[scout]=a
    w.creatures[0].pos=b
    assert w.view(scout)["threats"]==[]
    assert isinstance(w.view(i)["warning"],bool)


def test_dialogue_delivery_real_facts_and_reply():
    fixture=next(f for seed in range(5310000,5310100) if (f:=information_fixture(seed)))
    w,recipient,scout=fixture
    assert not any(f=="key" for _,f in w.local[recipient]["tiles"].values())
    actions = [Action() for _ in w.positions]
    opts = w.dialogue.offers(w,scout)
    i = next(j for j,p in enumerate(opts) if p.kind=="KEY_FOUND")
    assert all(p.kind!="KEY_FOUND" for p in w.dialogue.offers(w,recipient))
    assert not w.local[recipient]["social"]
    actions[scout]=Action(speak=i)
    quiet(w,actions)
    msg=w.local[recipient]["social"][0]
    assert msg["type"]=="KEY_FOUND" and msg["runner"]==scout
    assert msg["sent"]==0 and msg["received"]==1
    opts=w.dialogue.offers(w,recipient)
    reply=next(i for i,p in enumerate(opts) if p.kind=="ACKNOWLEDGE")
    actions=[Action() for _ in w.positions]
    actions[recipient]=Action(speak=reply)
    quiet(w,actions)
    follow=w.local[scout]["social"][0]
    assert follow["reply"]==msg["id"] and follow["recipient"]==scout


def test_range_respects_closed_edge_and_no_forgery():
    w = world()
    i,j=0,1
    a,b=w.layout.gates[0]
    w.tick=w.rules.daylight
    w.positions[i],w.positions[j]=a,b
    w.local=w.scan()
    opts=w.dialogue.offers(w,i)
    speak=next(k for k,p in enumerate(opts) if p.kind=="REQUEST_INFORMATION")
    actions=[Action() for _ in w.positions]
    actions[i]=Action(speak=speak)
    quiet(w,actions)
    assert not w.local[j]["social"]
    with pytest.raises(ValueError,match="Illegal"):
        quiet(w,[Action(speak=999)]+[Action() for _ in range(4)])
    with pytest.raises(ValueError,match="unobserved"):
        quiet(w,[Action(aim=(-99,-99))]+[Action() for _ in range(4)])


def test_v5_replay_and_gradient():
    rules=rules_for(13,"hidden",difficulty="calm",days=1)
    row,record,examples,_,_=play(rules,805,record=True,collect=True)
    copied=json.loads(json.dumps(record))
    assert verify5(copied)
    copied["outcome"]["exposed"]=not row["exposed"]
    with pytest.raises(ValueError):
        verify5(copied)
    model=Policy5()
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    old=model.options[-1].weight.detach().clone()
    assert np.isfinite(train_update(model,opt,examples[:45]))
    assert not torch.equal(old,model.options[-1].weight)
