"""Deterministic corridor creatures. No learned policy or shared knowledge."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Patrol:
    home: tuple[int, int]
    position: tuple[int, int]
    previous: tuple[int, int] | None = None


def distance(left, right):
    return sum(abs(a-b) for a,b in zip(left,right))


def spawn(world, count=None):
    count = world.rules.patrols if count is None else count
    occupied = {patrol.position for patrol in world.patrols}
    runners = [p for i,p in enumerate(world.positions) if world.active(i)]
    cells = [tuple(map(int,p)) for p in np.argwhere(world.board == 1)
             if tuple(p) not in world.protected and tuple(p) not in occupied
             and distance(p, (world.rules.size//2,)*2) >= 4
             and all(distance(p,runner) >= 2 for runner in runners)]
    rng = np.random.default_rng([world.seed, 7401, world.tick] if world.tick else [world.seed, 7401])
    return [Patrol(cells[i], cells[i]) for i in rng.permutation(len(cells))[:count]]


def visible(board, origin, target, sight):
    """Cardinal sight down uninterrupted ordinary corridor, including its endpoint."""
    y,x = origin
    a,b = target
    if (y != a and x != b) or distance(origin,target) > sight or board[target] != 1:
        return False
    dy,dx = (a>y)-(a<y), (b>x)-(b<x)
    return all(board[y+dy*k,x+dx*k] == 1 for k in range(1,distance(origin,target)))


def advance(world):
    rules = world.rules
    if world.tick % rules.patrol_period:
        return
    occupied = {p.position for p in world.patrols}
    for i, patrol in enumerate(world.patrols):
        y,x = old = patrol.position
        targets = [(distance(old,p), j, p) for j,p in enumerate(world.positions)
                   if world.active(j) and visible(world.board,old,p,rules.patrol_sight)]
        nearest = min(targets)[2] if targets else None
        possible = [(y+dy,x+dx) for dy,dx in ((-1,0),(1,0),(0,-1),(0,1))
                    if world.board[y+dy,x+dx] == 1 and (y+dy,x+dx) not in occupied
                    and (rules.patrol_roam or distance((y+dy,x+dx),patrol.home) <= rules.patrol_radius)]
        chase = [p for p in possible if nearest is not None and distance(p,nearest)<distance(old,nearest)]
        if chase:
            patrol.position = min(chase,key=lambda p:(distance(p,nearest),p))
        elif possible and (nearest is None or rules.patrol_roam):
            choices = [p for p in possible if p != patrol.previous] or possible
            rng = np.random.default_rng([world.seed,world.tick,i,7401])
            patrol.position = choices[int(rng.integers(len(choices)))]
        occupied.remove(old)
        occupied.add(patrol.position)
        if patrol.position != old:
            patrol.previous = old
        for runner,p in enumerate(world.positions):
            if (world.active(runner) and world.tick > world.stagger_until[runner]+1
                    and distance(patrol.position,p) <= 1
                    and visible(world.board,patrol.position,p,rules.patrol_sight)):
                world.stagger_until[runner] = world.tick + rules.patrol_stagger
                world.event("patrol_hit", runner=runner, patrol=i, cell=p)
                if rules.runner_health:
                    world.health[runner] -= 1
                    if not world.health[runner]:
                        world.event("runner_eliminated", runner=runner, patrol=i, cell=p)

