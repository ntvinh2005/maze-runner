"""Held-out evaluation, behavior metrics, tournament and versioned replay recording."""
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .baselines import LocalExplorer, RADIO_LABELS, radio_signals, reference, scripted_admin, shelter
from .policies import sample, tensors
from .world import Rules, World
from .radio import LABELS as REPORT_LABELS

EVAL_START = {"validation": 1_000_000_000, "test": 2_000_000_000}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False, separators=(",",":")),encoding="utf8")
    temporary.replace(path)


def digest(board,state):
    return hashlib.sha256(json.dumps([board.tolist(),state],sort_keys=True).encode()).hexdigest()


@torch.no_grad()
def episode(rules, seed, runner="reference", admin="random", *, device="cpu", record=False,
            labels=None, greedy=True, memory=True, communication="normal",
            policy_seed=None, controller=None, admin_strategy="greedy", admin_rollout=None,
            admin_decider=None, admin_trace=None, world=None, first_edit=None):
    if world is not None and (record or controller is None or world.rules!=rules or world.seed!=seed):
        raise ValueError("Continuations require an existing matching world and controller")
    world = World(rules,seed) if world is None else world
    action_seed = seed if policy_seed is None else policy_seed
    rng = np.random.default_rng([action_seed,917])
    if not greedy:
        torch.manual_seed(action_seed)
    n = rules.runners
    explorer = LocalExplorer(n,rng)
    hidden = (torch.zeros((1,n,runner.width),device=device)
              if controller is None and not isinstance(runner,str) else None)
    visited = [Counter([p]) for p in world.positions]
    distance = np.zeros(n,dtype=int)
    near = np.zeros(n,dtype=int)
    signals = Counter()
    edits = []
    if record:
        replay = dict(schema=1, source="simulation", seed=seed, policy_seed=action_seed, rules=asdict(rules),
                      policies=labels or {"runner":runner,"admin":admin}, communication=communication,
                      board=world.board.tolist(), plates=world.plates, gate=world.gate, exit=world.exit,
                      initial=world.snapshot(), frames=[])
        if rules.radio_memory:
            replay["radio_labels"] = list(REPORT_LABELS)
            if rules.radio_intentions:
                replay["radio_labels"].append("Heading here")
        elif runner=="local-radio":
            replay["radio_labels"] = list(RADIO_LABELS)
    while not world.done:
        admin_action = None
        admin_probs = None
        intentions = None
        public_edit_window = bool(world.needs_admin and rules.budget and world.tick)
        if world.needs_admin:
            if first_edit is not None:
                admin_action,first_edit = first_edit,None
            elif admin_decider is not None:
                admin_action = admin_decider(world,controller,rng)
            elif isinstance(admin,str):
                admin_action = scripted_admin(world,admin,rng)
            else:
                observe = admin.observe(world) if hasattr(admin,"observe") else world.global_observation()
                obs = tensors(observe,device)
                logits,admin_value = admin(*(x[None] for x in obs))
                distribution,action = sample(logits,greedy if admin_strategy=="greedy" else False)
                admin_action = int(action.item())
                if record or admin_trace is not None:
                    admin_probs = distribution.probs[0].tolist()
            if admin_trace is not None:
                admin_trace.append(dict(tick=world.tick,action=admin_action,legal=len(world.choices()),
                                        probabilities=admin_probs))
            cost = world.administer(admin_action)
            if admin_rollout is not None and not isinstance(admin,str):
                admin_rollout.append([*(x.cpu().numpy() for x in obs),admin_action,
                                      distribution.log_prob(action).item(),admin_value.item(),cost])
        observation = world.local()
        message = [0]*n
        probabilities = None
        if controller is not None:
            if hasattr(controller,"receive"):
                controller.receive(world.local_reports())
            moves = controller.choose(observation,world.tick,public_edit_window,
                                      [world.active(i) for i in range(n)],
                                      [h/max(1,rules.runner_health) for h in world.health])
            if hasattr(controller,"transmit"):
                message,intentions = controller.transmit()
        elif isinstance(runner,str):
            if runner == "reference":
                moves = reference(world)
            elif runner == "shelter":
                moves = shelter(world)
            elif runner in ("local","local-radio"):
                moves = explorer(observation)
                if runner=="local-radio" and rules.communication:
                    message = radio_signals(observation)
            elif runner == "random":
                moves = rng.integers(0,5,n).tolist()
            else:
                raise ValueError(f"Unknown Runner baseline {runner}")
        else:
            board,scalar = tensors(observation,device)
            logits,signals_logits,_,hidden = runner(board[:,None],scalar[:,None],
                                                    hidden if memory else torch.zeros_like(hidden))
            distribution,actions = sample(logits[:,0],greedy)
            moves = actions.tolist()
            if rules.communication:
                _, actions = sample(signals_logits[:,0],greedy)
                message = actions.tolist()
            if record:
                probabilities = distribution.probs.tolist()
        prev = world.positions.copy()
        active = [world.active(i) for i in range(n)]
        reward,admin_reward = world.step(moves,message,communication,intentions=intentions)
        if admin_rollout is not None and admin_rollout:
            admin_rollout[-1][-1] += admin_reward
        if controller is not None:
            controller.advance([(a-y,b-x) for (y,x),(a,b) in zip(prev,world.positions)],reward,
                               [world.active(i) for i in range(n)],world.done)
        for i,p in enumerate(world.positions):
            if active[i]:
                visited[i][p] += 1
                distance[i] += p != prev[i]
                near[i] += any(j!=i and active[j] and sum(abs(a-b) for a,b in zip(p,q))<=2
                               for j,q in enumerate(world.positions))
                signals[int(world.signals[i])] += 1
        if record:
            replay["frames"].append(dict(state=world.snapshot(), move=moves, send=message, admin=admin_action,
                                         reward=reward, move_probs=probabilities, admin_probs=admin_probs))
            if intentions is not None and any(p is not None for p in intentions):
                replay["frames"][-1]["intentions"] = intentions
    for event in world.events:
        if event["kind"] == "shift":
            edits.append(event)
    eligible_artifacts = len(world.initial_artifacts)
    visits_total = sum(len(v) for v in visited)
    cell_count = np.count_nonzero(world.board)
    result = dict(seed=seed, success=world.won, ticks=world.tick, escaped=sum(world.escaped),
                  runners=n, puzzle=world.solved if rules.puzzle else None,
                  artifacts=eligible_artifacts-len(world.artifacts), artifact_total=eligible_artifacts,
                  edits=world.edits, cost=world.edits*rules.edit_cost, invalid_edits=world.invalid_edits,
                  decisions=sum(e["kind"]=="decision" for e in world.events),
                  legal_nonnoop=sum(e["kind"]=="decision" and e["legal"]>1 for e in world.events),
                  team_return=world.team_return, admin_return=world.admin_return,
                  coverage=len(set().union(*(set(v) for v in visited)))/int(cell_count),
                  individual=[dict(unique=len(v), revisits=sum(v.values())-len(v), distance=int(distance[i]),
                                   near_ticks=int(near[i]), artifact_pickups=sum(
                                        e["kind"]=="artifact" and e["runner"]==i for e in world.events),
                                   plate_participation=sum(e["kind"]=="puzzle" and i in e["runners"]
                                                           for e in world.events))
                              for i,v in enumerate(visited)],
                  signal_counts=dict(signals) if rules.communication else {}, modifications=edits)
    if rules.patrols or rules.night_patrols:
        result["patrol_hits"] = sum(event["kind"]=="patrol_hit" for event in world.events)
    if rules.runner_health:
        result["eliminated"] = sum(world.eliminated(i) for i in range(n))
    if controller is not None:
        result["cognitive"] = controller.metrics()
    if record:
        replay.update(events=world.events, outcome=result, final_hash=digest(world.board,world.snapshot()))
        if controller is not None:
            replay["cognition"] = controller.recording()
    return result, replay if record else None


def verify_replay(replay):
    if replay["schema"] != 1:
        raise ValueError("Unsupported replay schema")
    world = World(Rules(**replay["rules"]),replay["seed"])
    if world.board.tolist()!=replay["board"]:
        raise ValueError("Replay initial board differs")
    for frame in replay["frames"]:
        if frame["admin"] is not None:
            world.administer(frame["admin"])
        reward,_ = world.step(frame["move"],frame["send"],replay["communication"],
                              intentions=frame.get("intentions"))
        if json.loads(json.dumps(world.snapshot())) != frame["state"] or reward != frame["reward"]:
            raise ValueError(f"Replay diverged at tick {world.tick}")
    if not world.done or world.won!=replay["outcome"]["success"] or digest(world.board,world.snapshot())!=replay["final_hash"]:
        raise ValueError("Replay outcome differs")
    if json.loads(json.dumps(world.events)) != replay["events"]:
        raise ValueError("Replay event stream differs")
    return True


def summarize(rows):
    n = len(rows)
    wins = sum(row["success"] for row in rows)
    rate = wins/n
    z = 1.95996398454
    denominator = 1+z*z/n
    center = (rate+z*z/(2*n))/denominator
    spread = z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denominator
    puzzles = [r["puzzle"] for r in rows if r["puzzle"] is not None]
    artifacts = sum(r["artifact_total"] for r in rows)
    decisions = sum(r["decisions"] for r in rows)
    eligible = sum(r["legal_nonnoop"] for r in rows)
    return dict(episodes=n, wins=wins, escape_rate=rate, wilson95=[max(0,center-spread),min(1,center+spread)],
                prevention_rate=1-rate, escaped_fraction=sum(r["escaped"] for r in rows)/sum(r["runners"] for r in rows),
                artifact_rate=sum(r["artifacts"] for r in rows)/artifacts if artifacts else None,
                puzzle_rate=sum(puzzles)/len(puzzles) if puzzles else None,
                success_ticks=sum(r["ticks"] for r in rows if r["success"])/wins if wins else None,
                mean_cost=sum(r["cost"] for r in rows)/n, mean_edits=sum(r["edits"] for r in rows)/n,
                invalid_edit_rate=sum(r["invalid_edits"] for r in rows)/decisions,
                legal_edit_rate=sum(r["edits"] for r in rows)/eligible if eligible else None,
                coverage=sum(r["coverage"] for r in rows)/n, team_return=sum(r["team_return"] for r in rows)/n,
                admin_return=sum(r["admin_return"] for r in rows)/n)


def evaluate(rules, runner, admin, *, episodes, split, offset=0, replay_dir=None, labels=None, **kwargs):
    if not 0 <= offset < 100_000_000 or not 1 <= episodes <= 100_000 or offset+episodes>100_000_000:
        raise ValueError("Invalid evaluation seed range")
    seeds = range(EVAL_START[split]+offset,EVAL_START[split]+offset+episodes)
    rows = []
    replays = []
    outcomes = set()
    for i,seed in enumerate(seeds):
        row,replay = episode(rules,seed,runner,admin,record=replay_dir is not None,labels=labels,**kwargs)
        rows.append(row)
        if replay is not None and row["success"] not in outcomes:
            outcomes.add(row["success"])
            path = Path(replay_dir)/f"{i:03d}-{'escape' if row['success'] else 'timeout'}.json"
            write_json(path,replay)
            verify_replay(json.loads(path.read_text(encoding="utf8")))
            replays.append(str(path))
    return dict(schema=1, rules=asdict(rules), split=split, labels=labels, settings=kwargs,
                summary=summarize(rows), episodes=rows, replays=replays)

