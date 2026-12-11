from types import SimpleNamespace

import numpy as np
import torch

from maze.v56_tactics import HungerEvasion, Step
from maze.v591 import Session591
from maze.v591_actor import Mind591
from maze.v591_survival import CRITIC_AGENT, CRITIC_GLOBAL, SurvivalCritic, design, rich_state, survival_rules
from maze.v591_world import setup591


def test_training_levels_preserve_light_and_independently_mix_reset_families():
    assert survival_rules(25,"light")==setup591("light",25)
    assert (survival_rules(25,"single").day_creatures,survival_rules(25,"single").night_creatures)==(1,0)
    assert (survival_rules(25,"limited-night").day_creatures,survival_rules(25,"limited-night").night_creatures)==(1,1)
    mix=[entry for block in range(12) for entry in design(5917,block,"single")]
    assert sum(preset=="farming" for (_,preset),_ in mix)==72
    assert {size for (size,_),reset in mix if reset=="assistance"}=={17,25,31}
    assert {preset for (_,preset),reset in mix if reset=="assistance"}=={"single","farming"}


def test_critic_is_permutation_invariant_and_has_no_actor_input_path():
    session=Session591(setup591("light",25),24,"born-c2")
    x=rich_state(session)
    head=x[:CRITIC_GLOBAL]
    bodies=x[CRITIC_GLOBAL:].reshape(-1,CRITIC_AGENT)
    rotated=np.concatenate((head,bodies[[4,2,0,3,1]].ravel()))
    model=SurvivalCritic()
    torch.testing.assert_close(model(torch.from_numpy(x)),model(torch.from_numpy(rotated)))
    assert all("critic" not in view for view in session.world.local)


def test_hunger_tactics_checks_stride_stagger_and_nocturnal_removal():
    schedule=SimpleNamespace(cycle=91,day_creatures=1,hunger_tick=.28,hunger_step=.1,
                             night=lambda t:t%91>=64)
    nav=SimpleNamespace(schedule=schedule,tick=89,mind=SimpleNamespace(position=(2,2)),
                        walk_tick=lambda t:t+(t%2),limit=96,edge=lambda *a:True,sprinter=True)
    view=dict(tick=89,health=2,needs={"satiety":0.},stagger=2,starvation_interval=2)
    planner=HungerEvasion(nav,view,{},(4,2))
    assert planner.choices((2,2),89)==[(Step(),((2,2),))]
    assert planner.choices((2,2),90)==[(Step(),((2,2),))]
    assert any(step.move for step,_ in planner.choices((2,2),92))
    assert not any(step.boost for step,_ in planner.choices((2,2),92))
    assert planner.creature_present(1,90) and not planner.creature_present(1,91)
    assert planner.creature_present(0,91)


def test_accepted_tasks_have_distinct_commitment_ids():
    session=Session591(setup591("farming",17),82,"born-learned",
                       model=object(),experiment={"commitments":True})
    view=session.world.local[0].copy()
    here=session.world.positions[0]
    task=dict(kind="rendezvous",target=here,initiator=0,partner=1,status="committed",
              created=0,expires=20,start=here)
    view["local_tasks"]=[dict(task,id=11),dict(task,id=12)]
    mind=session.minds[0]
    assert isinstance(mind,Mind591)
    mind.ingest(view)
    risk=mind.planning(view)
    goals=mind.candidate_goals(view,risk)
    keys=[mind.commitment_key(j,g) for j,g in enumerate(goals) if g.kind=="task"]
    assert [key[-1] for key in keys]==[11,12]
    assert keys[0][:3]==keys[1][:3]
