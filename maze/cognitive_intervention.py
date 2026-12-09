"""Paired policy decisions at the same recorded state, with spatial history removed."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .cognition import GoalPolicy, Mind
from .cognitive_run import trial
from .evaluate import EVAL_START, write_json
from .world import Rules, World


def measure(model, rules, seed):
    _,replay,team = trial(rules,seed,"goals",model,record=True)
    snapshots = {(s["agent"],s["tick"]):s["memory"] for s in team.snapshots}
    candidates = [d for d in team.decisions if len(snapshots[d["agent"],d["tick"]]["cells"])>49]
    if not candidates:
        return None
    original = candidates[0]
    tick,agent = original["tick"],original["agent"]
    world = World(rules,seed)
    for frame in replay["frames"][:tick]:
        if frame["admin"] is not None:
            world.administer(frame["admin"])
        world.step(frame["move"],frame["send"])
    if world.needs_admin:
        world.administer(replay["frames"][tick]["admin"])
    boards,scalars = world.local()
    mind = Mind()
    mind.position = tuple(snapshots[agent,tick]["position"])
    mind.visits = {mind.position:1}
    mind.observe(boards[agent],tick,False,False)
    goals = mind.goals()
    health = world.health[agent]/max(1,rules.runner_health)
    logits,_ = model(torch.from_numpy(mind.features(goals,scalars[agent],health,tick)))
    p = torch.softmax(logits,dim=-1).tolist()
    old = {(kind,target):prob for (kind,target,_),prob in zip(original["candidates"],original["probabilities"])}
    new = {(kind,target):prob for (kind,target,_),prob in zip(goals,p)}
    return dict(seed=seed,tick=tick,agent=agent,control=original["goal"][:2],intervention=goals[int(np.argmax(p))][:2],
                tv=.5*sum(abs(old.get(key,0)-new.get(key,0)) for key in old.keys()|new.keys()),
                control_probabilities=[dict(kind=k[0],target=k[1],p=v) for k,v in old.items()],
                intervention_probabilities=[dict(kind=k[0],target=k[1],p=v) for k,v in new.items()])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint,weights_only=True)
    if checkpoint["mode"]!="goals":
        parser.error("A learned goals checkpoint is required")
    model = GoalPolicy()
    model.load_state_dict(checkpoint["model"])
    rules = Rules(**checkpoint["rules"])
    rows = [measure(model,rules,EVAL_START["validation"]+100+i) for i in range(16)]
    used = [r for r in rows if r is not None]
    summary = dict(attempted=len(rows),eligible=len(used),
                   changed=sum(r["control"]!=r["intervention"] for r in used),
                   mean_tv=float(np.mean([r["tv"] for r in used])) if used else None)
    write_json(args.out,dict(summary=summary,rows=used,checkpoint=args.checkpoint.as_posix()))
    print(summary)


if __name__=="__main__":
    main()

