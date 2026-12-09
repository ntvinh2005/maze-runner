"""Imitate the privileged shelter baseline from local observations before PPO."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maze.__main__ import load_config
from maze.baselines import shelter
from maze.policies import Runner
from maze.train import source_digest
from maze.world import World


def collect(rules, seed, episodes, length):
    for episode in range(episodes):
        world = World(rules,seed*1_000_003+episode)
        frames = []
        while not world.done:
            if world.needs_admin:
                world.administer(0)
            board,scalars = world.local()
            actions = shelter(world)
            mask = [world.active(i) and world.tick>=world.stagger_until[i] for i in range(rules.runners)]
            frames.append((board,scalars,actions,mask))
            world.step(actions)
        for i in range(rules.runners):
            for start in range(0,len(frames),length):
                sequence = frames[start:start+length]
                board,scalars,actions,mask = [np.asarray([f[j][i] for f in sequence]) for j in range(4)]
                if mask.any():
                    yield tuple(np.pad(a,[(0,length-len(a))]+[(0,0)]*(a.ndim-1)) for a in (board,scalars,actions,mask))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/survival_training.json")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--seed",type=int,default=52)
    parser.add_argument("--episodes",type=int,default=280)
    parser.add_argument("--epochs",type=int,default=12)
    args = parser.parse_args()
    rules,cfg,_ = load_config(args.config)
    if not 0<=args.seed<99 or args.episodes<1 or args.epochs<1:
        parser.error("Use seed 0–98 and positive episode and epoch counts")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = Runner(cfg.width)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    data = tuple(torch.from_numpy(np.stack(a)) for a in zip(*collect(rules,args.seed,args.episodes,16)))
    batches = len(data[0])
    metrics = []
    for epoch in range(1,args.epochs+1):
        correct = total = 0
        for indices in torch.randperm(batches).split(64):
            board,scalars,actions,mask = (a[indices] for a in data)
            logits,*_ = model(board,scalars,torch.zeros(1,len(board),cfg.width))
            loss = cross_entropy(logits[mask],actions[mask].long())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += int((logits[mask].argmax(-1)==actions[mask]).sum())
            total += int(mask.sum())
        metrics.append(dict(epoch=epoch,training_action_accuracy=correct/total,samples=total))
        print(json.dumps(metrics[-1]),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    torch.save(dict(runner=model.state_dict(),training={"width":cfg.width},source_sha256=source_digest(),
                    source="local imitation of scripted:shelter",seed=args.seed),temporary)
    temporary.replace(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(metrics,indent=2),encoding="utf8")


if __name__=="__main__":
    main()

