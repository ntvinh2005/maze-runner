import json

import numpy as np
import torch

from maze.evaluate import EVAL_START,evaluate,summarize
from maze.policies import Administrator,Runner
from maze.train import Training,collect,gae,optimize,source_digest,train
from maze.world import Rules


def settings():
    torch.set_num_threads(1)
    return Rules(size=9,days=2,ticks=18,artifacts=0,puzzle=False,budget=1,shaping=.5), Training(
        width=16,envs=2,sequence=8,epochs=1,minibatch=8,gate_episodes=2)


def test_gae_timeout_and_bootstrap():
    advantage,returns = gae(np.array([0.,1.]),np.array([.3,.4]),.9,1.)
    assert np.allclose(returns,[.9,1.])
    _, returns = gae(np.array([0.,1.]),np.array([.3,.4]),.9,1.,[False,False],bootstrap=.5)
    assert np.allclose(returns,[1.305,1.45])


def test_recurrent_batch_does_not_mix_states():
    _, cfg = settings()
    runner = Runner(cfg.width)
    board = torch.rand(3,4,9,7,7)
    scalar = torch.rand(3,4,23)
    hidden = torch.rand(1,3,cfg.width)
    together = runner(board,scalar,hidden)
    single = runner(board[1:2],scalar[1:2],hidden[:,1:2])
    assert torch.allclose(together[0][1:2],single[0],atol=1e-6)
    previous = runner(board[:,:2],scalar[:,:2],hidden)[-1]
    latter = runner(board[:,2:],scalar[:,2:],previous)[0]
    assert torch.allclose(together[0][:,2:],latter,atol=1e-6)


def test_both_policies_get_finite_updates_and_frozen_parameters():
    rules,cfg = settings()
    runner,admin = Runner(cfg.width),Administrator(cfg.width)
    rng = np.random.default_rng(42)
    for faction,policy,opponent in (("runner",runner,admin),("admin",admin,runner)):
        original = [p.clone() for p in opponent.parameters()]
        data,report = collect(rules,cfg,[1,2],runner,admin,faction,"cpu",rng)
        if faction=="admin":
            assert sum(map(len,data))==report["admin_decisions"]<report["env_steps"]
        scores,_ = optimize(data,rules,cfg,policy,torch.optim.Adam(policy.parameters(),lr=0),faction,"cpu",rng)
        assert all(np.isfinite(list(scores.values())))
        assert scores["grad_norm"]>0 and abs(scores["approx_kl"])<1e-6
        assert all(torch.equal(a,b) for a,b in zip(original,opponent.parameters()))
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters())


def test_exact_fresh_rollout_resume(tmp_path):
    rules,cfg = settings()
    options = dict(seed=7,device="cpu",seconds=30,threads=1)
    first = train(rules,cfg,tmp_path/"resume",steps=1,**options)
    rows = json.loads((first.parent/"run.json").read_text())
    target = rows["counters"]["env_steps"]+1
    second = train(rules,cfg,first.parent,steps=target,resume=first,**options)
    full = train(rules,cfg,tmp_path/"full",steps=target,**options)
    a,b = (torch.load(p,weights_only=True) for p in (second,full))
    assert a["source_sha256"]==source_digest()
    assert a["counters"]==b["counters"]
    assert all(torch.equal(a["runner"][k],v) for k,v in b["runner"].items())


def test_determinism_and_metric_denominators():
    rules,_ = settings()
    settings_ = dict(episodes=3,split="validation")
    one = evaluate(rules,"random","static",**settings_)
    assert one==evaluate(rules,"random","static",**settings_)
    assert one["episodes"][0]["seed"]==EVAL_START["validation"]<EVAL_START["test"]
    score = summarize(one["episodes"])
    assert score["puzzle_rate"] is None and score["artifact_rate"] is None
    assert score["escaped_fraction"] == sum(r["escaped"] for r in one["episodes"])/(3*rules.runners)

