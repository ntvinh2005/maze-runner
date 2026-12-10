"""Regression checks for balanced depletion, recovery and V5.2 compatibility."""
import json
from pathlib import Path

import numpy as np
import pytest

from maze.v521 import RecoveryTrial, recovery_config
from maze.v5_world import Action
from maze.v52_agents import Mind52
from maze.v52_match import setup as rules_for, verify52
from maze.v52_world import World52
from maze.world import MOVES


def test_legacy_replay_is_unchanged():
    path = Path("artifacts/v52/recordings/learned-escape.json")
    assert verify52(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("size", [13, 17, 25, 31])
def test_daylight_walking_budget(size):
    w = World52(rules_for(size, "needs", economy="balanced", capabilities=False, days=1), 8104)
    original = w.positions[0]
    for _ in range(w.rules.daylight):
        y, x = w.positions[0]
        move = MOVES.index((w.store[0]-y,w.store[1]-x) if (y,x)!=w.store
                           else (original[0]-y,original[1]-x))
        w.step5([Action(move=move), *[Action() for _ in w.positions[1:]]])
    assert w.distance[0] == w.rules.daylight
    assert w.energy[0] == pytest.approx(100.-.40*64-.20*w.rules.daylight)
    assert 40 <= w.energy[0] <= 65
    assert w.satiety[0] == pytest.approx(100.-.28*64-.10*w.rules.daylight)
    assert w.results()["sunset_samples"] == len(w.positions)


def test_activity_costs_and_night_parameters_are_independent():
    old = rules_for(17,"strong-night")
    new = rules_for(17,"strong-night",economy="balanced",farming_energy=2.25)
    assert (old.day_creatures,old.night_creatures,old.night_chase,old.night_sensing) == (
        new.day_creatures,new.night_creatures,new.night_chase,new.night_sensing)
    assert (old.farming_energy,old.climbing_energy,old.holding_energy)==(1.2,6.,4.)
    assert (new.climbing_energy,new.holding_energy)==(4.,4.)
    w = World52(new,8104)
    w.positions[0]=w.crops[0].cell
    tools = w.tools(0)
    w.step5([Action(tool=tools.index(("plant",0))), *[Action() for _ in w.positions[1:]]])
    assert w.energy[0] == pytest.approx(100.-2.25-.40)
    with pytest.raises(ValueError):
        rules_for(17,economy="balanced",climbing_energy=-1)


@pytest.mark.parametrize("case", ["exhausted","pantry","ration","sleep","assisted"])
def test_recovery_controls_are_legal_and_resume_movement(case):
    trial = RecoveryTrial(case,5720000,recovery_config("rebalanced"),None)
    assert trial.run()["success"]


def test_recovery_uses_local_goals_and_masks_blocked_locomotion():
    w = World52(rules_for(17,"needs",economy="balanced",initial_energy=0),8104)
    move, sample, _ = Mind52().decide(w.local[0],w.dialogue.offers(w,0),w.tools(0),[],
                                      None,None,np.random.default_rng(42),collect=True)
    assert move.move == move.boost == 0
    assert np.all(sample[0][:,-3] == 1)
    assert ("rest",None) in w.tools(0)
