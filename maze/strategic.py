"""Contextual goal selection and risk-aware planning from each Runner's own map."""
from dataclasses import dataclass
import heapq

import numpy as np
import torch
from torch import nn

from .cognition import Mind, action
from .cognitive_run import Team
from .world import MOVES

KINDS = ("wait","frontier","glade","relic","exit","plate")
FEATURES = 16
STATE = 21


def distance(a,b):
    return abs(a[0]-b[0])+abs(a[1]-b[1])


@dataclass(frozen=True)
class Goal:
    kind: str
    target: tuple
    route: tuple
    cost: float
    risk: float
    stale: float


class Strategy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(FEATURES,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
        self.context = nn.Sequential(nn.Linear(96+STATE,80),nn.SiLU(),nn.Linear(80,64),nn.SiLU())
        self.actor = nn.Sequential(nn.Linear(112,48),nn.SiLU(),nn.Linear(48,1))
        self.value = nn.Linear(64,1)
        self.radio = nn.Linear(64,5)

    def forward(self,features,state,legal):
        tokens = self.embed(features)
        mean = (tokens*legal[...,None]).sum(-2)/legal.sum(-1,keepdim=True)
        strongest = tokens.masked_fill(~legal[...,None],-torch.inf).amax(-2)
        context = self.context(torch.cat([mean,strongest,state],-1))
        shared = context.unsqueeze(-2).expand(*tokens.shape[:-1],64)
        scores = self.actor(torch.cat([tokens,shared],-1)).squeeze(-1)
        return scores.masked_fill(~legal,-torch.inf),self.value(context).squeeze(-1),self.radio(context)


class StrategicMind(Mind):
    def remember(self,crop,tick,edit,opened):
        self.observe(crop,tick,edit,edit)
        for cell in self.cells.values():
            if cell.feature in ("gate","exit"):
                cell.wall = not opened

    def evidence(self,reports,tick):
        y,x = self.position
        threats = [(p,1-(tick-seen)/7) for p,seen in self.threats.items()]
        relics, intentions = set(), {}
        for report in reports:
            if report.cell is None:
                continue
            p = (y+report.cell[0],x+report.cell[1])
            age = tick-report.tick
            if report.kind==2 and age<7:
                threats.append((p,.65*(1-age/7)))
            if report.kind==1 and (p not in self.visible or self.cells[p].feature=="relic"):
                relics.add(p)
            if report.kind==4:
                intentions[p] = intentions.get(p,0)+1
        risk = {}
        for (y,x),strength in threats:
            for dy,dx in ((0,0),*MOVES[1:],(-2,0),(2,0),(0,-2),(0,2),(-1,-1),(-1,1),(1,-1),(1,1)):
                p = (y+dy,x+dx)
                risk[p] = max(risk.get(p,0.),strength/(1+abs(dy)+abs(dx)))
        return risk,relics,intentions

    def path_tree(self,risk,planner):
        if planner=="bfs" or not risk and not self.stale_since:
            return self.routes()
        parents = {self.position:None}
        costs = {self.position:0.}
        queue = [(0.,self.position)]
        while queue:
            cost,p = heapq.heappop(queue)
            if cost!=costs[p]:
                continue
            for dy,dx in MOVES[1:]:
                q = (p[0]+dy,p[1]+dx)
                cell = self.cells.get(q)
                if cell is None or cell.wall:
                    continue
                total = cost+1+4.5*risk.get(q,0.)+.65*(cell.seen<self.stale_since)
                if total<costs.get(q,float("inf")):
                    parents[q],costs[q] = p,total
                    heapq.heappush(queue,(total,q))
        return parents

    def choices(self,risk,relics,progress,planner):
        parents = self.path_tree(risk,planner)
        groups = {kind:[] for kind in KINDS}
        remaining,solved,opened = progress
        for p in parents:
            cell = self.cells[p]
            kind = "relic" if p in relics and remaining else cell.feature
            if ((kind=="relic" and remaining) or (kind=="plate" and not solved)
                    or (kind=="exit" and opened) or kind=="glade"):
                groups[kind].append(p)
            if p!=self.position and any((p[0]+dy,p[1]+dx) not in self.cells for dy,dx in MOVES[1:]):
                groups["frontier"].append(p)
        if not groups["frontier"]:
            groups["frontier"] = [p for p in parents if p!=self.position and self.cells[p].feature not in ("gate","exit")]
        candidates = [Goal("wait",self.position,(),0.,risk.get(self.position,0.),0.)]
        for kind in KINDS[1:]:
            points = groups[kind]
            if kind=="frontier":
                points.sort(key=lambda p:(self.visits.get(p,0),distance(p,self.position),p))
                points = points[:6]
            elif kind=="glade":
                points = sorted(points,key=lambda p:distance(p,self.position))[:3]
            for p in points:
                route = self.path(p,parents)
                risk_sum = sum(risk.get(q,0.) for q in route)
                stale = sum(self.cells[q].seen<self.stale_since for q in route)
                cost = len(route)+(4.5*risk_sum+.65*stale if planner=="risk" else 0.)
                candidates.append(Goal(kind,p,route,cost,risk_sum,stale/max(1,len(route))))
        return candidates


def expert(goals,state,features):
    """Information-matched teacher. Only used for labels or a named baseline."""
    health,daylight,night,opened = state[:4]
    home = min((len(g.route) for g in goals if g.kind=="glade"),default=100)
    at_home = any(g.kind=="glade" and not g.route for g in goals)
    hazard = state[6]
    urgent = night or (daylight>=0 and home+3>=daylight*40 and hazard>.05)
    scores = []
    for goal,feature in zip(goals,features):
        kind = goal.kind
        if kind=="exit":
            score = 24 if len(goal.route)<=10 or goal.risk<.50 else 16
        elif kind=="relic":
            score = 19 if not urgent else 10
        elif kind=="plate":
            score = (19 if not urgent else 12)-11*feature[-2]-8*feature[-3]
            if not goal.route:
                score += 6
        elif kind=="frontier":
            score = 10-5*feature[-4]+2*feature[-1]
        elif kind=="glade":
            score = 16 if urgent and (hazard>.05 or health<.8 or night) else 5
            if at_home and not night:
                score -= 5
        else:
            score = 11 if night and at_home and not opened else -2
        score -= .28*len(goal.route)+(5 if health<.8 else 3)*goal.risk
        scores.append(score)
    return int(np.argmax(scores))


class StrategicTeam(Team):
    def __init__(self,rules,model,rng,*,record=False,sampled=False,planner="risk"):
        super().__init__(rules.runners,"v3",model,rng,greedy=not sampled,record=record,interval=6,gamma=rules.gamma)
        self.rules,self.planner = rules,planner
        self.minds = [StrategicMind() for _ in self.minds]
        self.last = [None]*rules.runners
        self.previous = ["wait"]*rules.runners
        self.reports = [[] for _ in self.minds]
        self.radio_use = 0

    def receive(self,reports):
        self.reports = reports

    def transmit(self):
        return self.messages,self.intentions

    def features(self,mind,goals,crop,scalar,health,tick,risk,intentions,teammates,previous,reports):
        y,x = mind.position
        rows = []
        for goal in goals:
            dy,dx = goal.target[0]-y,goal.target[1]-x
            unknown = sum((goal.target[0]+a,goal.target[1]+b) not in mind.cells for a,b in MOVES[1:])
            rows.append([float(goal.kind==kind) for kind in KINDS]+[
                dy/16,dx/16,len(goal.route)/24,goal.cost/32,goal.risk,goal.stale,
                min(mind.visits.get(goal.target,0),5)/5,float(goal.target in teammates),
                min(1,intentions.get(goal.target,0)),unknown/4])
        home = min((len(g.route) for g in goals if g.kind=="glade"),default=-1)
        clock = float(scalar[6])
        dusk = clock*self.rules.ticks if self.rules.night_ticks and clock>=0 else -1.
        state = [health,dusk/40,float(self.rules.night_ticks>0 and clock<0),scalar[3],
                 scalar[0],scalar[1],max(risk.get(mind.position,0.),min(1.,sum(risk.values())/8)),
                 min(1,len(teammates)/3),float(crop[7,3,3]<0),home/24,
                 (dusk-home)/40 if home>=0 and dusk>=0 else -1.]
        state.extend(float(previous==k) for k in KINDS)
        state.extend(max((max(0.,1-(tick-r.tick-1)/max(1,self.rules.radio_memory)) for r in reports if r.kind==k),
                         default=0.) for k in range(1,5))
        return np.asarray(rows,np.float32),np.asarray(state,np.float32)

    def choose(self,observation,tick,edit_window,active,health):
        boards,scalars = observation
        moves = [0]*len(self.minds)
        self.messages = moves.copy()
        self.intentions = [None]*len(self.minds)
        for i,mind in enumerate(self.minds):
            if not active[i]:
                continue
            crop,scalar,reports = boards[i],scalars[i],self.reports[i]
            remaining,solved,opened = float(scalar[1]),bool(scalar[2]),bool(scalar[3])
            night = bool(self.rules.night_ticks and scalar[6]<0)
            prior = self.last[i]
            mind.remember(crop,tick,edit_window,opened)
            risk,relics,intentions = mind.evidence(reports,tick)
            visible_threat = bool((crop[8]<0).any())
            fresh = {(r.kind,r.sender,r.cell) for r in reports if tick-r.tick==1 and r.kind in (1,2)}
            current = self.current[i]
            if current:
                kind,target,_ = current["goal"]
                route = current["route"]
                if route and route[0]==mind.position:
                    route = route[1:]
                blocked = next((p for p in route if mind.cells[p].wall),None)
                reason = None
                if (kind=="relic" and (not remaining or target in mind.visible and mind.cells[target].feature!="relic")
                        or kind=="plate" and solved or kind=="exit" and not opened):
                    reason = "objective changed"
                elif blocked is not None:
                    reason = "observed blocked corridor"
                elif prior and prior[:4]!=(night,health[i],remaining,solved):
                    reason = "phase, health or mission changed"
                elif prior and (visible_threat and not prior[4] or fresh-prior[5]):
                    reason = "new threat or radio evidence"
                elif mind.position==target and kind not in ("wait","plate","glade"):
                    reason = "arrived"
                elif tick-current["tick"]>=self.interval:
                    reason = "budget elapsed"
                if reason:
                    self.close(i,tick,reason)
                    if reason=="observed blocked corridor":
                        current["blocked_cell"] = blocked
                    mind.events.append((tick,reason,mind.position))
                    self.previous[i] = kind
                else:
                    current["route"] = route
            self.last[i] = (night,health[i],remaining,solved,visible_threat,fresh)
            if self.current[i] is None:
                goals = mind.choices(risk,relics,(remaining,solved,opened),self.planner)
                y,x = mind.position
                peers = [(y+int(a)-3,x+int(b)-3) for a,b in np.argwhere(crop[6]>0)]
                features,state = self.features(mind,goals,crop,scalar,health[i],tick,risk,intentions,
                                               peers,self.previous[i],reports)
                supported = np.asarray([True,bool(crop[4].any()),visible_threat,
                                        bool(self.rules.night_ticks and (night or scalar[6]<=.15)),
                                        self.rules.radio_intentions],bool)
                if not self.rules.communication:
                    supported[1:] = False
                teacher = expert(goals,state,features)
                order = (4,2,3,1) if goals[teacher].kind=="plate" else (2,1,3,4)
                radio_teacher = next((j for j in order if supported[j]),0) if peers else 0
                if self.model is None:
                    choice,message,probs,radio_probs = teacher,radio_teacher,None,None
                else:
                    logits,_,radio_logits = self.model(torch.from_numpy(features),torch.from_numpy(state),
                                                      torch.ones(len(goals),dtype=torch.bool))
                    probs = torch.softmax(logits,-1).numpy()
                    radio_probs = torch.softmax(radio_logits.masked_fill(~torch.from_numpy(supported),-torch.inf),-1).numpy()
                    choice = int(probs.argmax() if self.greedy else self.rng.choice(len(probs),p=probs/probs.sum()))
                    message = int(radio_probs.argmax() if self.greedy else self.rng.choice(5,p=radio_probs/radio_probs.sum()))
                goal = goals[choice]
                candidates = [(g.kind,g.target,g.route) for g in goals]
                decision = dict(agent=i,tick=tick,goal=candidates[choice],route=goal.route,
                                candidates=candidates,index=choice,features=features,state=state,
                                probabilities=None if probs is None else probs.tolist(),
                                radio_probabilities=None if radio_probs is None else radio_probs.tolist(),
                                radio_mask=supported,radio_action=message,teacher=teacher,radio_teacher=radio_teacher,
                                route_cost=goal.cost,route_risk=goal.risk,route_uncertainty=goal.stale,
                                time_margin=float(state[10]*40))
                self.current[i] = decision
                self.decisions.append(decision)
                self.messages[i] = message
                self.radio_use += bool(message)
                if message==4:
                    self.intentions[i] = (goal.target[0]-y,goal.target[1]-x)
                mind.events.append((tick,"goal selected",goal.target,goal.kind))
            current = self.current[i]
            moves[i] = action(mind.position,current["route"])
            if self.record:
                self.snapshots.append(dict(agent=i,tick=tick,route=current["route"],selected=current["tick"],
                                           memory=mind.snapshot(tick)))
        return moves

    def metrics(self):
        return dict(**super().metrics(),sent_actions=self.radio_use,
                    reconsiders=sum(d["reason"] in ("new threat or radio evidence","phase, health or mission changed")
                                    for d in self.decisions),
                    blocked=sum(d["reason"]=="observed blocked corridor" for d in self.decisions),
                    goals={kind:sum(d["goal"][0]==kind for d in self.decisions) for kind in KINDS})

    def recording(self):
        private = {"features","state","radio_mask"}
        return dict(schema=1,coordinates="spawn-relative",mode=self.mode,interval=self.interval,frames=self.snapshots,
                    goals=[{**{k:v for k,v in d.items() if k not in private},"discounted_interval_reward":r}
                           for d,_,r in self.returns()])

