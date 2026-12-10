import json
from types import SimpleNamespace

import numpy as np

from maze.cognition import Cell
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v55 import actor_for
from maze.v56 import match
from maze.v56_navigation import Schedule, TimedNavigation, estimate
from maze.v56_tactics import Evasion, Step


def world(cells,*,tick=0,stag=0,mode="ordinary",available=True,shortcuts=(),gates=(),risk=None):
    mind=SimpleNamespace(cells={p:Cell(False,f,0) for p,f in cells.items()},position=(0,0),
                         shortcuts={frozenset(x) for x in shortcuts},gates={frozenset(x) for x in gates},stale_since=1)
    view={"tick":tick,"remaining":30,"stagger":stag,"scheduled":bool(gates),"climb_available":available,
          "capability":mode,"needs":None,"health":1,"climbing":False,"night":tick%10>=6,"left":6-tick%10}
    return TimedNavigation(mind,view,Schedule(10,6),risk or {}),view


def test_gate_uses_physical_time_before_closing_despite_risk_and_staleness():
    path={(0,0):"",(0,1):"",(0,2):"glade"}
    nav,_=world(path,tick=4,gates=(((0,1),(0,2)),),risk={(0,1):5.})
    plan=nav.routes((0,0))[(0,2)]
    assert plan.arrival==6
    assert plan.score(4)>20
    assert plan.first==("walk",3,0)


def test_gate_waits_for_dawn_without_crossing_unknown_tiles():
    nav,_=world({(0,0):"",(0,1):"glade",(0,3):""},tick=6,gates=(((0,0),(0,1)),))
    routes=nav.routes((0,0))
    assert routes[(0,1)].arrival==11 and routes[(0,1)].first==("wait",)
    assert (0,2) not in routes and (0,3) not in routes


def test_sprinter_both_substeps_same_tick_and_initial_stagger():
    cells={(0,i):"" for i in range(3)}
    nav,_=world(cells,tick=2,mode="sprinter")
    plan=nav.routes((0,0))[(0,2)]
    assert plan.arrival==3 and plan.first==("walk",3,3)
    nav,_=world(cells,tick=2,mode="sprinter",stag=3)
    plan=nav.routes((0,0))[(0,1)]
    assert plan.arrival==4 and plan.first==("wait",)


def test_climb_accounts_for_three_ticks_and_phase_limit():
    cells={(0,0):"",(0,2):""}
    nav,_=world(cells,tick=4,mode="climber",available=False,shortcuts=(((0,0),(0,2)),))
    plan=nav.routes((0,0))[(0,2)]
    assert plan.arrival==9 and plan.first==("wait",)
    nav,_=world(cells,tick=4,mode="climber",shortcuts=(((0,0),(0,2)),))
    plan=nav.routes((0,0))[(0,2)]
    assert plan.arrival==7 and plan.first==("climb",(0,2))


def test_roundtrip_estimates_known_gate_and_actual_resource_rates():
    nav,v=world({(0,0):"glade",(0,1):"",(0,2):""},tick=4,gates=(((0,0),(0,1)),))
    v["needs"]=dict(energy=80.,satiety=50.,ration=1)
    routes=nav.routes((0,0))
    forecast=estimate(routes[(0,2)],routes[(0,0)],v,nav)
    assert forecast["ticks"]==2 and forecast["home_ticks"]==5
    assert forecast["energy"]==78.8 and forecast["satiety"]==49.24
    assert forecast["return_feasible"] and forecast["daylight_margin"]<0


def test_visible_collision_triggers_local_evasion():
    nav,v=world({(0,i):"" for i in range(-4,5)})
    search=Evasion(nav,v,{0:((0,1),0)},(0,4))
    step,facts=search.search(Step(3),[("none",None)])
    try:
        assert facts and facts["after"]<facts["before"]
        assert step.move!=3
    finally:
        search.paths.cache_clear()


def test_large_map_adapter_preserves_frozen_checkpoint_shapes():
    from maze.v55_match import rules_for
    from maze.v56 import Mind56, Session56

    init_worker()
    rules=rules_for("b0","farming",31)
    w=Session56(rules,5_974_000,"c1").world
    actor=actor_for()
    summaries=[]
    for mode in ("c1","c3"):
        mind=Mind56(mode,Schedule.from_rules(rules))
        _,entry,_=mind.decide(w.local[0],w.dialogue.offers(w,0),w.tools(0),[],actor,None,
                              np.random.default_rng(56),collect=True)
        summaries.append(entry)
    timed,expedition=summaries
    assert timed[0].shape==expedition[0].shape
    assert timed[1].shape==expedition[1].shape
    assert 2.4<timed[1][1]<2.5 and 1.59<expedition[1][1]<1.61


def test_tactical_replay_still_uses_original_deterministic_world():
    init_worker()
    for mode in ("c0","c2","c3"):
        _,replay=match(mode,5_962_000,actor_for(),preset="light",record=True)
        assert verify52(json.loads(json.dumps(replay)))
