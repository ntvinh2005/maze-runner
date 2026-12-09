import json

import numpy as np
import pytest

from maze.baselines import reference
from maze.evaluate import episode, verify_replay
from maze.world import EXIT, FLOOR, GATE, WALL, Rules, World


@pytest.mark.parametrize("size",[9,13,17,21])
@pytest.mark.parametrize("seed",[0,7,93])
def test_generation_and_reference(size,seed):
    rules = Rules(size=size)
    a,b = World(rules,seed),World(rules,seed)
    assert np.array_equal(a.board,b.board)
    assert a.positions == b.positions
    assert len(set(a.positions)) == rules.runners
    assert a.witness()[0] <= rules.horizon
    summary,_ = episode(rules,seed,"reference","delay")
    assert summary["success"] and summary["puzzle"] and summary["artifacts"]==2


def test_invalid_move_and_pickup():
    w = World(Rules(size=9,shaping=.6),0)
    w.administer(0)
    original = w.positions.copy()
    progress,_ = w.step([-1,99,0,0])
    assert w.positions==original and progress<=0
    artifact = min(w.artifacts)
    w.positions[0] = artifact
    reward,_ = w.step([0]*4)
    assert reward>0 and artifact not in w.artifacts
    reward,_ = w.step([0]*4)
    assert reward<=0 and sum(e["kind"]=="artifact" for e in w.events)==1


def test_two_distinct_agents_and_overlap():
    w = World(Rules(size=9,artifacts=0,shaping=.6),3)
    w.administer(0)
    first,second = w.plates
    w.positions = [first]*4
    w.step([0]*4)
    assert not w.solved
    w.positions = [second]*4
    w.step([0]*4)
    assert not w.solved
    w.positions[1] = first
    assert w.step([0]*4)[0]>0
    assert w.solved and w.open
    assert w.step([0]*4)[0]<=0
    assert sum(e["kind"]=="puzzle" for e in w.events)==1


def test_timeout_does_not_award_partial_escape():
    w = World(Rules(size=9,days=1,ticks=40,artifacts=0,puzzle=False),1)
    w.administer(0)
    w.positions[0] = w.exit
    assert w.step([0]*4)==(0.,0.)
    assert sum(w.escaped)==1 and not w.done
    w.tick = w.rules.horizon-1
    assert w.step([0]*4)==(-1.,1.)
    assert w.done and not w.won
    with pytest.raises(RuntimeError):
        w.step([0]*4)


def test_terminal_success_exact_reward():
    w = World(Rules(size=9,artifacts=0,puzzle=False),1)
    w.administer(0)
    w.positions = [w.exit]*4
    assert w.step([0]*4)==(1.,-1.)
    assert w.done and w.won


def test_lock_border_and_mask():
    w = World(Rules(size=13),19)
    assert w.board[w.gate]==GATE and w.board[w.exit]==EXIT
    choices = w.choices()
    assert len(choices)>1 and choices is w.choices()
    _,features,mask = w.global_observation()
    assert mask.sum()==len(choices) and mask[0]
    before = w.board.copy()
    positions = w.positions.copy()
    opened,closed = choices[1]
    assert np.allclose(features[1,:4],np.asarray(choices[1]).flatten()/12)
    assert w.administer(1)==-w.rules.edit_cost
    assert w.board[opened]==FLOOR and w.board[closed]==WALL
    assert w.budget==2 and w.positions==positions
    diff = {tuple(p) for p in np.argwhere(before!=w.board)}
    assert diff=={opened,closed} and not diff.intersection(w.protected|set(positions))
    assert w.structural(w.board) and w.witness()[0]<=w.rules.horizon
    assert w.admin_return==-w.rules.edit_cost


def test_budget_and_impossible_state_disable_edits():
    w = World(Rules(size=9,budget=0),2)
    assert w.choices()==[None]
    board = w.board.copy()
    assert w.administer(999)==0
    assert w.invalid_edits==1 and np.array_equal(w.board,board)
    w = World(Rules(size=9),2)
    w.tick = w.rules.horizon-1
    assert w.witness()[0]>1
    assert w.choices()==[None]


def test_observation_boundary_and_signal_timing():
    w = World(Rules(size=21,communication=True),2)
    w.administer(0)
    a,b = w.local()
    assert a.shape==(4,9,7,7) and b.shape==(4,23)
    hidden = [(int(y),int(x)) for y,x in np.argwhere(w.board==FLOOR)
              if all(abs(y-p[0])>3 or abs(x-p[1])>3 for p in w.positions)]
    w.artifacts = {hidden[0]}
    left = w.local()
    w.artifacts = {hidden[1]}
    right = w.local()
    assert all(np.array_equal(x,y) for x,y in zip(left,right))
    assert not w.messages.any()
    w.step([0]*4,[1,2,3,0])
    assert w.messages[0].tolist()==[0,2,3,0]
    assert w.local()[1][0,9]==1
    w.step([0]*4,[1,2,3,0],"disabled")
    assert not w.messages.any()


def test_json_replay_roundtrip_and_tampering():
    rules = Rules(size=9,days=4,ticks=16)
    row,replay = episode(rules,900,"reference","random",record=True)
    payload = json.loads(json.dumps(replay))
    assert row["success"] and verify_replay(payload)
    payload["frames"][0]["state"]["budget"] = 100
    with pytest.raises(ValueError,match="diverged"):
        verify_replay(payload)

