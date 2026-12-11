import json

import torch

from maze.v55 import actor_for
from maze.v591 import Session591
from maze.v591_actor import FactorPolicy, distribution
from maze.v591_panel import paired, panel
from maze.v591_resets import opportunities
from maze.v591_train import atomic_checkpoint, job_at, manifest_file, reset_at
from maze.v591_world import make_world, setup591


def test_expanded_panel_is_fixed_and_disjoint():
    scenarios=panel()
    keys={r["seed"] for r in scenarios}
    assert len(keys)==len(scenarios)==32
    # Historic test scenarios use the 82,591,000 namespace plus map offsets.
    assert min(keys)>100_000_000
    assert {(r["size"],r["preset"]) for r in scenarios}=={
        (17,"farming"),(25,"farming"),(31,"farming"),(25,"light"),(31,"light")}
    # Arm matching is by seed and the frozen deterministic C2 control.
    rows=[dict(arm="c2",mode="greedy",seed=2,success=False),
          dict(arm="50k",mode="sampled",seed=2,success=True),
          dict(arm="50k",mode="sampled",seed=3,success=True)]
    report=paired(rows)[0]
    assert report["count"]==report["improved"]==1


def test_stage_b_schedule_retains_anchors_and_introduces_light():
    early={job_at(591,i,"b",100000)[1:] for i in range(20)}
    late={job_at(591,i,"b",150000)[1:] for i in range(20)}
    assert (17,"farming") in early and (17,"farming") in late
    assert (25,"navigation") in early
    for size in (25,31):
        assert (size,"light") in early and (size,"light") in late
    assert [reset_at(i,"b",5) for i in (4,9,14,19)]==[
        "mission","pantry","assistance","commitment"]
    assert reset_at(9,"a",5)=="mission"


def test_reset_targets_come_from_actual_legal_actions():
    w=make_world(setup591("farming",17),700)
    w.positions[0]=w.store
    assert opportunities(w)["pantry"]
    w.food=0
    w.positions[1]=w.positions[0]
    w.rations[0]=1
    w.satiety[1]=30
    assert opportunities(w)["assistance"]
    w.rations[1]=1
    assert not opportunities(w)["assistance"]


def test_legal_curriculum_probe_records_actual_sampling_temperature():
    actor=FactorPolicy(actor_for()).eval()
    session=Session591(setup591(),708, "born-learned",model=actor,training=True,audit=True)
    w=session.world
    w.positions[0]=w.store
    w.local=w.scan()
    mind=session.minds[0]
    mind.tool_exploration_until=w.tick+48
    session.actions(actor,None,"learned","scripted",None,"none")
    head=next(h for h in mind.trace591 if h.kind=="tool")
    assert head.temperature==1.25
    assert mind.option_counts["legal-pack"]==1
    probabilities=distribution(actor,head.kind,head.rows,head.context,head.partners,head.team,head.temperature)
    assert abs(probabilities[head.chosen]-head.logp)<1e-6


def test_atomic_checkpoint_and_manifest_can_be_replaced(tmp_path):
    path=tmp_path/"actor.pt"
    doc=tmp_path/"actor.json"
    for tick in (25,30):
        atomic_checkpoint(path,{"ticks":tick,"rng":torch.zeros(4)})
        manifest_file(doc,{"ticks":tick})
        assert torch.load(path,weights_only=True)["ticks"]==tick
        assert json.loads(doc.read_text())["ticks"]==tick
    assert set(p.name for p in tmp_path.iterdir())=={"actor.pt","actor.json"}
