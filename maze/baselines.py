"""Scripted policies used as controls, with explicit observation access."""
from collections import Counter

import numpy as np

from .world import GLADE, MOVES, distances

RADIO_LABELS = ("Silence","Relic nearby","Patrol nearby","Retreat time")


def radio_signals(observation):
    """Scripted example vocabulary derived from each sender's own observation."""
    boards,scalars = observation
    return [0 if scalar[5] else 2 if (crop[8]<0).any() else 1 if crop[4].any()
            else 3 if scalar[6]<0 or scalar[6]<=.15 else 0
            for crop,scalar in zip(boards,scalars)]


class LocalExplorer:
    """Explores legal neighbors using only local crops and integrated own movements."""
    def __init__(self,n,rng):
        self.rng = rng
        self.visits = [Counter() for _ in range(n)]
        self.position = [(0,0)]*n

    def __call__(self, observation):
        board, scalars = observation
        actions = []
        for i, (crop, scalars_i) in enumerate(zip(board,scalars)):
            y,x = self.position[i]
            self.visits[i][y,x] += 1
            if scalars_i[5] or crop[7,3,3]<0:
                actions.append(0)
                continue
            scores = []
            for move,(a,b) in enumerate(MOVES):
                row,col = 3+a,3+b
                if crop[0,row,col]:
                    continue
                score = self.visits[i][y+a,x+b] + .3*(move==0) + self.rng.random()*.3
                if crop[4,row,col] or (scalars_i[3] and crop[3,row,col]):
                    score -= 100
                if crop[5,row,col] and not scalars_i[2]:
                    score -= 4
                scores.append((score,move))
            move = min(scores)[1]
            a,b = MOVES[move]
            self.position[i] = (y+a,x+b)
            actions.append(move)
        return actions


def reference(world):
    _, actions = world.witness()
    return [actions.get(i,0) for i in range(world.rules.runners)]


def shelter(world):
    """Privileged scripted control that reserves time to seek shelter before dusk."""
    actions = reference(world)
    if not world.rules.night_ticks:
        return actions
    center = (world.rules.size//2,) * 2
    distance, route = distances(world.board,center,world.open)
    until_dusk = world.rules.ticks-world.rules.night_ticks-world.tick%world.rules.ticks
    for i,p in enumerate(world.positions):
        if world.active(i) and (world.night or until_dusk<=distance.get(p,0)+5):
            actions[i] = 0 if world.board[p]==GLADE else route.get(p,0)
    return actions


def scripted_admin(world, kind, rng):
    if kind == "static":
        return 0
    choices = world.choices()
    if kind == "random":
        return int(rng.integers(len(choices)))
    if kind != "delay":
        raise ValueError(f"Unknown Administrator baseline {kind}")
    before,_ = world.witness()
    best = (before,0)
    for i,(opened,closed) in enumerate(choices[1:],1):
        board = world.board.copy()
        board[opened],board[closed] = 1,0
        length,_ = world.witness(board)
        if length > best[0]:
            best = length,i
    return best[1]

