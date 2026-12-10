import json

import numpy as np
import torch

from maze.admin31 import run_trial, paired
from maze.administrator import EditPolicy, branch, counterfactual, encoded_candidates
from maze.evaluate import episode, verify_replay
from maze.strategic import Strategy, StrategicTeam
from maze.world import Rules, World


def test_counterfactual_exact_continuation_leaves_source_untouched():
    torch.set_num_threads(1)
    rules = Rules(size=9,days=2,ticks=20,artifacts=1,puzzle=False,budget=2,
                  edit_interval=5,communication=True,signal_radius=2,radio_memory=6,radio_intentions=True)
    runner = Strategy()
    static,_ = run_trial(rules,145,runner)
    taken = []

    def intercept(world,team,rng):
        if not taken and world.tick and len(world.choices())>1:
            board = world.board.copy()
            snapshot = world.snapshot()
            state = json.dumps(team.rng.bit_generator.state,sort_keys=True)
            memory = [mind.snapshot(world.tick) for mind in team.minds]
            probe = counterfactual(world,team,np.random.default_rng(19),2)
            taken.append(probe.outcomes[0])
            assert probe.outcomes[0]==branch(world,team,0)
            assert np.array_equal(world.board,board)
            assert world.snapshot()==snapshot
            assert [mind.snapshot(world.tick) for mind in team.minds]==memory
            assert json.dumps(team.rng.bit_generator.state,sort_keys=True)==state
            assert all(i<len(world.choices()) for i in probe.outcomes)
        return 0

    row,replay = run_trial(rules,145,runner,decider=intercept,record=True)
    assert taken, "Expected a mid-episode edit opportunity"
    assert taken[0]=={k:static[k] for k in taken[0]}
    assert row["admin_return"]==static["admin_return"]
    assert verify_replay(json.loads(json.dumps(replay)))


def test_all_encoded_edits_are_legal_noop_stays_available_and_padding_is_masked():
    world = World(Rules(size=13,budget=3),90)
    world_before = world.board.copy()
    board,features,legal = encoded_candidates(world)
    assert np.array_equal(world.board,world_before)
    assert legal[0] and features[0,10]==0
    assert len(world.choices())==int(legal.sum())>1
    assert np.all(features[1:int(legal.sum()),10]>0)
    model = EditPolicy()
    logits,_ = model(*(torch.from_numpy(a) for a in (board,features,legal)))
    assert logits[0].item()==0
    assert torch.isfinite(logits[legal]).all()
    assert torch.isneginf(logits[~legal]).all()
    for opened,closed in world.choices()[1:]:
        assert closed not in world.positions and closed not in world.protected
        changed = world.board.copy()
        changed[opened],changed[closed] = 1,0
        assert world.structural(changed)
        assert world.witness(changed)[0]<=world.rules.horizon


def test_optional_windows_follow_schedule_without_increasing_budget():
    world = World(Rules(size=9,days=2,ticks=21,artifacts=0,puzzle=False,budget=1,edit_interval=4),46)
    world.administer(0)
    for _ in range(4):
        world.step([0]*4)
    assert world.needs_admin and world.budget==1
    assert world.tick==4 and len(world.choices())>1
    world.administer(1)
    assert world.budget==0
    for _ in range(4):
        world.step([0]*4)
    assert not world.needs_admin


def test_paired_objective_includes_cost_and_both_directions():
    def row(win,net,ticks=10):
        return {"success":win,"admin_return":net,"ticks":ticks}
    a = [row(False,.975),row(True,-1.025),row(False,1),row(True,-1)]
    b = [row(True,-1),row(False,1),row(True,-1),row(True,-1,8)]
    report = paired(a,b)
    assert (report["learned_only"],report["baseline_only"])==(2,1)
    assert np.isclose(report["prevention_gap"],.25)
    assert np.isclose(report["net_gap"],.4875)
    assert report["mean_escape_delay_on_joint_successes"]==2

