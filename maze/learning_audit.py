"""Measure actor drift on fixed, teacher-visited observations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .baselines import shelter
from .evaluate import EVAL_START, write_json
from .train import load_policy
from .world import Rules, World


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/survival_training.json"))
    parser.add_argument("--actor",action="append",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    policies = [load_policy(p,"runner","cpu") for p in args.actor]
    rules = Rules(**json.loads(args.config.read_text(encoding="utf8"))["world"])
    scores = np.zeros((len(policies),4))
    seeds = list(range(EVAL_START["validation"]+200,EVAL_START["validation"]+232))
    for seed in seeds:
        world = World(rules,seed)
        hidden = [torch.zeros((1,rules.runners,p.width)) for p in policies]
        while not world.done:
            if world.needs_admin:
                world.administer(0)
            board,scalar = (torch.from_numpy(a)[:,None] for a in world.local())
            active = torch.tensor([world.active(i) for i in range(rules.runners)])
            teacher = torch.tensor(shelter(world))
            log_probs = []
            for i,policy in enumerate(policies):
                logits,_,_,hidden[i] = policy(board,scalar,hidden[i])
                log_probs.append(logits[:,0][active].log_softmax(-1))
            anchor = log_probs[0].exp()
            for i,p in enumerate(log_probs):
                scores[i] += [((log_probs[0]-p)*anchor).sum().item(),
                              (p.argmax(-1)==teacher[active]).sum().item(),
                              -(p.exp()*p).sum().item(),active.sum().item()]
            world.step(teacher.tolist())
    rows = []
    for path,(kl,agreement,entropy,n) in zip(args.actor,scores):
        rows.append(dict(checkpoint=path.as_posix(),samples=int(n),kl_from_anchor=kl/n,
                         expert_action_agreement=agreement/n,entropy=entropy/n))
    write_json(args.out,dict(seeds=seeds,source="scripted shelter trajectories",anchor=args.actor[0].as_posix(),rows=rows))
    print(rows)


if __name__=="__main__":
    main()

