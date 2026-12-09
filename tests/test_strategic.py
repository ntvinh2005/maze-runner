import json

import numpy as np
import torch

from maze.evaluate import verify_replay
from maze.cognition import Cell
from maze.strategic import KINDS, Strategy, StrategicMind
from maze.v3 import Aggregated, play, update
from maze.world import Rules, World


def test_obsolete_objectives_do_not_erase_known_routes():
    mind = StrategicMind()
    mind.cells = {(0,i):Cell(False,kind,0) for i,kind in enumerate(("glade","relic","plate","exit"))}
    before = mind.choices({},set(),(1,False,False),"risk")
    after = mind.choices({},set(),(0,True,True),"risk")
    assert {"relic","plate"} <= {goal.kind for goal in before}
    assert {"relic","plate"}.isdisjoint(goal.kind for goal in after)
    target = next(g for g in after if g.kind=="exit")
    assert target.route==((0,1),(0,2),(0,3))
    assert mind.cells[0,1].feature=="relic"


def test_risk_plans_a_detour_and_never_enters_unknown_cells():
    mind = StrategicMind()
    mind.cells = {(y,x):Cell(False,"",0) for y in range(2) for x in range(3)}
    mind.cells[0,2].feature = "exit"
    risk = {(0,1):1.}
    short,safer = [next(g for g in mind.choices(risk,set(),(0,True,True),mode) if g.kind=="exit")
                   for mode in ("bfs","risk")]
    assert len(short.route)==2 and short.risk==1
    assert len(safer.route)==4 and safer.risk==0
    assert set(safer.route)<=mind.cells.keys()


def test_intent_delivery_and_local_reference_frame():
    world = World(Rules(size=9,runners=2,puzzle=False,communication=True,signal_radius=2,
                        radio_memory=3,radio_intentions=True),155)
    world.administer(0)
    world.positions = [(4,4),(4,5)]
    assert not world.local_reports()[1]
    world.step([0,0],[4,0],intentions=[(1,0),None])
    packet, = world.local_reports()[1]
    assert (packet.kind,packet.sender,packet.tick,packet.cell)==(4,0,0,(1,-1))
    assert not world.local_reports()[0]
    world.step([0,0],[0,0],intervention="disabled")
    assert not any(world.local_reports())
    world.step([0,0],[4,0],intervention="no-intentions",intentions=[(1,0),None])
    assert not any(world.local_reports())


def test_strategic_replay_and_finite_aggregated_update():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    rules = Rules(size=9,days=1,ticks=36,puzzle=False,budget=0,communication=True,
                  signal_radius=2,radio_memory=6,radio_intentions=True)
    model = Strategy()
    _,replay,team = play(rules,33,model,record=True,sampled=True)
    assert verify_replay(json.loads(json.dumps(replay)))
    assert sum(d["duration"] for d in team.decisions)>0
    assert all(d["goal"][0] in KINDS for d in team.decisions)
    memory = Aggregated()
    memory.add(team.returns())
    initial_count = sum(memory.sizes())
    memory.add(team.returns())
    assert sum(memory.sizes())==2*initial_count
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    assert np.isfinite(update(model,optimizer,memory.sample(np.random.default_rng(8),32))).all()


def test_masked_padding_has_no_effect_on_strategy_logits():
    from maze.strategic import FEATURES,STATE
    model = Strategy()
    candidates = torch.randn(3,FEATURES)
    state = torch.randn(STATE)
    logits,value,_ = model(candidates,state,torch.ones(3,dtype=torch.bool))
    expanded = torch.cat((candidates,torch.randn(2,FEATURES)),dim=0)
    extended,val,_ = model(expanded,state,torch.tensor([True,True,True,False,False]))
    assert torch.allclose(logits,extended[:3],atol=1e-6)
    assert torch.isneginf(extended[3:]).all()
    assert torch.allclose(value,val,atol=1e-6)


def test_administrator_rollout_aggregates_sparse_rewards_and_updates_only_admin():
    from maze.policies import Administrator
    from maze.train import Training,optimize

    torch.set_num_threads(1)
    rules = Rules(size=9,days=2,ticks=28,puzzle=False,budget=1)
    runner,admin = Strategy(),Administrator(16)
    samples = []
    row,_,_ = play(rules,410,runner,admin,admin_rollout=samples)
    assert len(samples)==row["decisions"]
    assert np.isclose(sum(s[-1] for s in samples),row["admin_return"])
    assert all(s[2][s[3]] for s in samples)
    prior = [p.detach().clone() for p in runner.parameters()]
    optimizer = torch.optim.Adam(admin.parameters())
    metrics,_ = optimize([samples],rules,Training(width=16,epochs=1),admin,optimizer,"admin","cpu",
                         np.random.default_rng(8))
    assert np.isfinite(metrics["value_loss"])
    assert all(torch.equal(before,after) for before,after in zip(prior,runner.parameters()))

