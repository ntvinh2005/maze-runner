"""Decentralized spatial memory and goal candidates, independent of World state."""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .world import MOVES

KINDS = ("wait","frontier","glade","relic","exit","plate","step")
FEATURES = len(KINDS)+11


@dataclass
class Cell:
    wall: bool
    feature: str
    seen: int


class Mind:
    def __init__(self):
        self.position = (0,0)
        self.cells = {}
        self.visits = {(0,0):1}
        self.events = deque(maxlen=24)
        self.stale_since = 0
        self.visible = set()
        self.threats = {}

    def observe(self,crop,tick,night,topology_possible):
        if night and topology_possible:
            self.stale_since = tick
        y,x = self.position
        self.visible = set()
        self.threats = {p:t for p,t in self.threats.items() if tick-t<=6}
        discovered = changed = 0
        for row in range(7):
            for col in range(7):
                point = (y+row-3,x+col-3)
                self.visible.add(point)
                wall = bool(crop[0,row,col])
                feature = next((kind for channel,kind in ((1,"glade"),(4,"relic"),(2,"gate"),(3,"exit"),(5,"plate"))
                                if crop[channel,row,col]),"")
                before = self.cells.get(point)
                discovered += before is None
                changed += before is not None and before.wall!=wall
                self.cells[point] = Cell(wall,feature,tick)
                if crop[8,row,col]<0 and point not in self.threats:
                    self.events.append((tick,"threat sighting",point))
                if crop[8,row,col]<0:
                    self.threats[point] = tick
        if discovered:
            self.events.append((tick,"cells observed",self.position,discovered))
        if changed:
            self.events.append((tick,"geometry contradicted",self.position,changed))

    def move(self,delta):
        if delta!=(0,0):
            self.position = (self.position[0]+delta[0],self.position[1]+delta[1])
            self.visits[self.position] = self.visits.get(self.position,0)+1

    def routes(self):
        paths = {self.position:None}
        queue = deque([self.position])
        while queue:
            point = queue.popleft()
            for dy,dx in MOVES[1:]:
                neighbor = (point[0]+dy,point[1]+dx)
                if neighbor not in paths and neighbor in self.cells and not self.cells[neighbor].wall:
                    paths[neighbor] = point
                    queue.append(neighbor)
        return paths

    def path(self,point,parents):
        route = []
        while point!=self.position:
            route.append(point)
            point = parents[point]
        return tuple(reversed(route))

    def goals(self,primitive=False):
        if primitive:
            y,x = self.position
            return [("step",(y+dy,x+dx),((y+dy,x+dx),) if action else ())
                    for action,(dy,dx) in enumerate(MOVES)]
        paths = self.routes()
        groups = {kind:[] for kind in KINDS[1:-1]}
        for p in paths:
            cell = self.cells.get(p)
            if not cell:
                continue
            if cell.feature in groups:
                groups[cell.feature].append(p)
            if p!=self.position and any((p[0]+a,p[1]+b) not in self.cells for a,b in MOVES[1:]):
                groups["frontier"].append(p)
        result = [("wait",self.position,())]
        for kind,points in groups.items():
            limit = 6 if kind=="frontier" else 3
            routes = [(p,self.path(p,paths)) for p in points]
            routes.sort(key=lambda pair:(len(pair[1]),self.visits.get(pair[0],0),pair[0]))
            result.extend((kind,p,route) for p,route in routes[:limit] if p!=self.position or kind=="plate")
        return result

    def features(self,goals,scalar,health,tick):
        distance = min((len(route) for kind,_,route in goals if kind=="glade"),
                       default=0 if self.cells[self.position].feature=="glade" else -1)
        values = []
        for kind,p,route in goals:
            y,x = self.position
            threat = max((1-(tick-seen)/7 for loc,seen in self.threats.items()
                          if abs(p[0]-loc[0])+abs(p[1]-loc[1])<=2),default=0.)
            values.append([float(k==kind) for k in KINDS]+[
                (p[0]-y)/12,(p[1]-x)/12,len(route)/24,min(5,self.visits.get(p,0))/5,
                scalar[0],scalar[1],scalar[3],scalar[6],health,distance/24,threat])
        return np.asarray(values,np.float32)

    def snapshot(self,tick):
        return dict(position=self.position,visible=sorted(self.visible),
                    cells=[[y,x,c.wall,c.feature,c.seen,self.visits.get((y,x),0)]
                           for (y,x),c in sorted(self.cells.items())],stale_since=self.stale_since,
                    threats=[[*p,seen] for p,seen in sorted(self.threats.items())],events=list(self.events),
                    tick=tick)


class GoalPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(FEATURES,32),nn.Tanh(),nn.Linear(32,1))
        self.value = nn.Sequential(nn.Linear(FEATURES,32),nn.Tanh(),nn.Linear(32,1))

    def forward(self,features):
        return self.score(features).squeeze(-1),self.value(features.mean(dim=-2)).squeeze(-1)


def heuristic(goals):
    """Information-matched reference sharing the exact candidate generator and BFS."""
    order = {"relic":0,"exit":1,"plate":2,"frontier":3,"glade":4,"wait":5}
    return min(range(len(goals)),key=lambda i:order[goals[i][0]])


def action(position,route):
    if not route:
        return 0
    y,x = position
    return MOVES.index((route[0][0]-y,route[0][1]-x))

