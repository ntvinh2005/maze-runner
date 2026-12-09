import json

import numpy as np
import torch
from torch.distributions import Categorical

from maze.cognition import GoalPolicy,Mind
from maze.cognitive_bench import backtrack,crop,reconfigure
from maze.cognitive_run import Team,trial
from maze.evaluate import verify_replay
from maze.policies import Runner
from maze.train import Training,collect,runner_batches
from maze.world import Rules


def test_map_alignment_independence_and_hidden_goal():
    first,other = Mind(),Mind()
    first.observe(crop({(0,0),(0,1),(0,2),(0,3),(0,4)},(0,0),(0,4)),0,False,False)
    assert (0,4) not in first.cells and not other.cells
    assert all(kind!="glade" for kind,_,_ in first.goals())
    first.move((0,1))
    first.observe(crop({(0,0),(0,1),(0,2),(0,3),(0,4)},(0,1),(0,4)),1,False,False)
    assert first.cells[0,4].feature=="glade"
    assert (0,0) in first.cells and first.visits[0,1]==1


def test_isolated_backtrack_and_reconfiguration():
    assert backtrack(9,True)==9
    assert backtrack(9,False) is None
    assert all(reconfigure(9)[key] for key in (
        "old_path_available_before_observation","success","staled_remote_cell"))


def test_option_duration_and_replay():
    rules = Rules(size=9,days=1,ticks=20,artifacts=0,puzzle=False,budget=0)
    result,replay,team = trial(rules,500,"goals",GoalPolicy(),record=True,sampled=True)
    assert verify_replay(json.loads(json.dumps(replay)))
    covered = sum(d["duration"] for d in team.decisions)
    assert 0<covered<=result["ticks"]*rules.runners
    for decision,total,interval in team.returns():
        assert 0<decision["duration"]<=team.interval
        assert np.isfinite([total,interval]).all()
    assert all(np.isclose(sum(d["probabilities"]),1) for d in replay["cognition"]["goals"])


def test_old_recurrent_log_probs_are_reproduced():
    torch.set_num_threads(1)
    rules = Rules(size=9,days=1,ticks=32,artifacts=0,puzzle=False,budget=0,communication=True)
    cfg = Training(width=16,sequence=5)
    model = Runner(cfg.width)
    episodes,_ = collect(rules,cfg,[412,213],model,"static","runner","cpu",np.random.default_rng(8))
    board,scalar,move,signal,old,_,_,valid,hidden = map(torch.from_numpy,runner_batches(episodes,rules,cfg))
    with torch.no_grad():
        logits,signals,_,_ = model(board,scalar,hidden[None].contiguous())
        current = Categorical(logits=logits).log_prob(move)+Categorical(logits=signals).log_prob(signal)
    assert torch.allclose(current[valid],old[valid],rtol=0,atol=2e-6)
    assert torch.allclose((current[valid]-old[valid]).exp(),torch.ones_like(old[valid]),atol=2e-6)


def test_option_discount_preserves_shared_payoff_after_exit():
    team = Team(2,"goals",None,np.random.default_rng(1),gamma=.9)
    team.rewards = [0.,1.,2.]
    team.decisions = [{"tick":0,"duration":2},{"tick":2,"duration":1}]
    first,second = list(team.returns())
    assert np.isclose(first[2],.9)
    assert np.isclose(first[1],.9+.9**2*2)
    assert np.isclose(second[1],2.)


def test_memory_event_history_is_bounded():
    mind = Mind()
    for t in range(40):
        mind.observe(crop({(0,t)},mind.position,(0,0)),t,False,False)
        mind.move((0,1))
    assert len(mind.events)==24
    assert mind.events[-1][0]==39

