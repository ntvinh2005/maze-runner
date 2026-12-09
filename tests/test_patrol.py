import json

import numpy as np

from maze.evaluate import episode, verify_replay
from maze.patrol import Patrol, advance, visible
from maze.world import Rules, World


def test_sight_requires_an_uninterrupted_corridor():
    board = np.ones((5,5), dtype=int)
    assert visible(board,(2,1),(2,4),3)
    assert not visible(board,(2,1),(2,4),2)
    assert not visible(board,(2,1),(3,4),5)
    board[2,2] = 0
    assert not visible(board,(2,1),(2,4),5)
    board[2,2] = 2
    assert not visible(board,(2,1),(2,4),5)


def test_attack_staggers_without_eliminating_runner():
    world = World(Rules(size=9,patrols=1,patrol_period=2,patrol_stagger=2),42)
    world.administer(0)
    world.board[1,1:4] = 1
    world.positions[0] = (1,2)
    world.patrols = [Patrol((1,1),(1,1))]
    world.step([0]*4)
    world.step([0]*4)
    assert world.snapshot()["stagger"][0]==2
    assert world.local()[0][0,7,3,3]==-1
    assert world.local()[0][0,8,3,3]==-1
    for _ in range(2):
        world.step([3,0,0,0])
        assert world.positions[0]==(1,2)
    world.step([3,0,0,0])
    assert world.positions[0]==(1,3)
    assert not world.escaped[0]
    assert any(event["kind"]=="patrol_hit" for event in world.events)


def test_patrol_replay_roundtrip_and_legal_candidates():
    rules = Rules(size=13,days=4,ticks=25,patrols=3)
    world = World(rules,9)
    occupied = {patrol.position for patrol in world.patrols}
    assert all(closed not in occupied for _,closed in world.choices()[1:])
    _, replay = episode(rules,9,"random","random",record=True)
    exported = json.loads(json.dumps(replay))
    assert exported["initial"]["patrols"]
    assert verify_replay(exported)


def test_night_wave_and_dawn_leave_glade_safe():
    rules = Rules(size=13,days=3,ticks=20,night_ticks=6,patrols=1,night_patrols=6,runner_health=2)
    world = World(rules,9)
    world.administer(0)
    for _ in range(14):
        world.step([0]*4)
    assert world.night and world.needs_admin and len(world.patrols)==7
    world.administer(0)
    for _ in range(6):
        world.step([0]*4)
    assert not world.night and len(world.patrols)==1 and world.health==[2]*4
    assert [e["tick"] for e in world.events if e["kind"]=="dawn"]==[20]


def test_lethal_attack_removes_runner_from_play():
    world = World(Rules(size=9,patrols=1,patrol_period=2,runner_health=2),42)
    world.administer(0)
    world.board[1,1:4] = 1
    world.positions[0] = (1,2)
    world.patrols = [Patrol((1,1),(1,1))]
    for _ in range(6):
        world.step([0]*4)
    assert world.eliminated(0) and not world.active(0)
    world.step([3,0,0,0])
    assert world.positions[0]==(1,2) and not world.escaped[0] and not world.won
    assert sum(event["kind"]=="runner_eliminated" for event in world.events)==1


def test_runner_receives_public_phase_clock():
    rules = Rules(size=9,days=3,ticks=20,night_ticks=6,runner_health=2)
    world = World(rules,9)
    for tick, expected in [(0,.70),(13,.05),(14,-.30),(19,-.05),(20,.70)]:
        world.tick = tick
        _, scalar = world.local()
        assert np.allclose(scalar[:,6], expected)


def test_roaming_patrol_moves_past_its_old_territory():
    rules = Rules(size=9,patrols=1,patrol_roam=True,patrol_radius=1,patrol_period=1)
    world = World(rules,42)
    world.board[1,1:5] = 1
    world.board[2,1:5] = 0
    world.patrols = [Patrol((1,1),(1,2),(1,1))]
    world.tick = 1
    advance(world)
    assert world.patrols[0].position==(1,3)


def test_spatial_signals_use_next_observation_and_two_cell_range():
    world = World(Rules(size=9,communication=True,signal_radius=2),42)
    world.administer(0)
    world.board[1,1:5] = 1
    world.positions = [(1,1),(1,3),(1,4),(4,4)]
    assert world.messages[0].tolist()==[0,0,0,0]
    world.step([0]*4,[0,1,2,3])
    assert world.messages[0].tolist()==[0,1,0,0]
    world.step([0,0,4,0],[0,0,2,0])
    assert world.messages[0].tolist()==[0,0,2,0]


def test_structured_radio_remembers_local_sighting_until_expiry():
    rules = Rules(size=9,communication=True,signal_radius=2,radio_memory=3,artifacts=1)
    world = World(rules,42)
    world.administer(0)
    world.board[1,1:5] = 1
    world.positions = [(1,1),(1,3),(4,4),(5,4)]
    world.artifacts = {(1,4)}
    world.step([0]*4,[0,1,2,0])
    assert world.messages[0,1]==1
    assert world.signals[2]==0
    assert world.snapshot()["inboxes"][0][0]["cell"]==(1,4)
    board,scalars = world.local()
    assert np.isclose(board[0,7,3,6],.4)
    assert scalars[0,8]==1
    world.step([0]*4)
    assert world.messages[0,1]==0
    assert 0<world.local()[1][0,8]<1
    world.step([0]*4)
    assert world.inboxes[0]
    world.step([0]*4)
    assert not world.inboxes[0]


def test_disabling_radio_clears_remembered_reports():
    world = World(Rules(size=9,communication=True,signal_radius=2,radio_memory=5),42)
    world.administer(0)
    world.artifacts = {(3,3)}
    world.step([0]*4,[1,1,1,1])
    assert world.inboxes[0]
    world.step([0]*4,intervention="disabled")
    assert not any(world.inboxes)

