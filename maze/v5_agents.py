"""Shared contextual strategy with set-scored speech and interaction actions."""
from collections import deque
import heapq
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .cognition import action as navigate
from .strategic import Goal, Strategy
from .v4_agents import Mind4, expert, load_v4, translate
from .v4_world import manhattan
from .v5_social import KINDS, TTL
from .v5_world import ABILITIES, Action, PROFILES
from .world import MOVES

EXTRA = 12
OPTION = len(KINDS)+len(ABILITIES)+8
CHECKPOINT = Path("artifacts/v5-training/team/best.pt")
SABOTAGE = Path("artifacts/v5-training/saboteur/best.pt")
DETECTOR = Path("artifacts/v5-training/detector/best.pt")
V4_NAVIGATION = Path("artifacts/v4-training/runner/best.pt")


class Policy5(nn.Module):
    def __init__(self,transfer=None):
        super().__init__()
        self.strategy = load_v4(transfer) if transfer is not None else Strategy()
        self.goal_delta = nn.Sequential(nn.Linear(16+21+EXTRA,48),nn.SiLU(),nn.Linear(48,1))
        self.options = nn.Sequential(nn.Linear(OPTION+21+EXTRA,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.goal_delta[-1].weight)
        nn.init.zeros_(self.goal_delta[-1].bias)

    def forward(self,goals,state,extra,mask,options,valid):
        logits,value,_ = self.strategy(goals,state,mask)
        context = torch.cat((state,extra),-1)
        def attach(rows):
            return torch.cat((rows,context.unsqueeze(-2).expand(*rows.shape[:-1],context.shape[-1])),-1)
        goal_logits = logits+self.goal_delta(attach(goals)).squeeze(-1)
        option_logits = self.options(attach(options)).squeeze(-1).masked_fill(~valid,-torch.inf)
        return goal_logits,value,option_logits


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(6,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,features):
        return self.score(features).squeeze(-1)


def load5(path,detector=False):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    if checkpoint.get("version")!=5:
        raise ValueError("Expected a V5 checkpoint")
    model = Detector() if detector else Policy5()
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def select(logits,rng,sampled):
    values = torch.softmax(logits,dim=-1).detach().numpy()
    return int(rng.choice(len(values),p=values/values.sum())) if sampled else int(values.argmax())


class Mind5(Mind4):
    def __init__(self):
        super().__init__()
        self.social = deque(maxlen=36)
        self.contacts = {}
        self.carry_watch = {}
        self.shortcuts = set()
        self.belief_evidence = {}

    def ingest(self,view):
        super().ingest(view)
        pos = self.position
        for e in view["social"]:
            cell = None if e["cell"] is None else translate(pos,e["cell"])
            self.social.append(dict(e,cell=cell))
        self.social = deque((e for e in self.social if view["tick"]-e["received"]<=TTL[e["type"]]),maxlen=36)
        self.shortcuts.update(frozenset((translate(pos,a),translate(pos,b))) for a,b in view["climbs"])
        for i,p,held in view["team"]:
            q = translate(pos,p)
            self.contacts[i] = (q,view["tick"])
            sightings = self.carry_watch.setdefault(i,deque(maxlen=24))
            if held:
                sightings.append((view["tick"],q))
        for key,(p,t) in list(self.reports.items()):
            kind = key[1]
            if (kind=="key" and view["acquired"]) or (p in self.visible and self.cells[p].wall):
                self.reports.pop(key)
        self.belief_evidence = {e["id"]:e for e in self.social if e["type"] in ("KEY_FOUND","EXIT_FOUND")
                              and e["cell"] in self.cells and self.cells[e["cell"]].feature in ("key","exit")}

    def path_tree(self,risk,view):
        parents = {self.position:None}
        costs = {self.position:0.}
        queue = [(0.,self.position)]
        special = {}
        if view["climb_available"]:
            for edge in self.shortcuts:
                p,q = sorted(edge)
                special.setdefault(p,[]).append(q)
                special.setdefault(q,[]).append(p)
        speed = .75 if view["capability"]=="sprinter" else 1.
        while queue:
            total,p = heapq.heappop(queue)
            if total!=costs[p]:
                continue
            walk = [(translate(p,d),speed) for d in MOVES[1:]]
            links = walk+[(q,3.) for q in sorted(special.get(p,()))]
            for q,tempo in links:
                cell = self.cells.get(q)
                if cell is None or cell.wall or not self.crossing(p,q,view,total):
                    continue
                cost = total+tempo+4.2*risk.get(q,0)+.35*(cell.seen<self.stale_since)
                if cost<costs.get(q,float("inf")):
                    parents[q],costs[q] = p,cost
                    heapq.heappush(queue,(cost,q))
        return parents,costs

    def goals5(self,v,risk):
        goals = super().candidates(v,risk)
        if any(e["type"] in ("REQUEST_HELP","EXIT_FOUND","KEY_FOUND") for e in self.social):
            parents,costs = self.path_tree(risk,v)
            already = {(g.kind,g.target) for g in goals}
            for e in reversed(self.social):
                cell = e["cell"]
                if cell is None or e["type"] not in ("REQUEST_HELP","EXIT_FOUND","KEY_FOUND"):
                    continue
                if e["type"]=="KEY_FOUND" and (v["acquired"] or v["unlocked"]):
                    continue
                if e["type"]=="EXIT_FOUND" and not (v["held"] or v["unlocked"]):
                    continue
                if e["type"]=="REQUEST_HELP" and v["tick"]-e["received"]>7:
                    continue
                kind = {"REQUEST_HELP":"team","EXIT_FOUND":"exit","KEY_FOUND":"key"}[e["type"]]
                if cell in parents and (kind,cell) not in already and cell!=self.position:
                    route = self.path(cell,parents)
                    goals.append(Goal(kind,cell,route,costs[cell],sum(risk.get(q,0) for q in route),0))
                    already.add((kind,cell))
                if len(goals)>=19:
                    break
        return goals

    def feature_view(self,v,goals,risk):
        rows,state = self.features(goals,v,risk)
        state[7] *= 3/(v["population"]-1)
        state[0] = v["health"]/v["max_health"]
        extra = [float(v["capability"]==p) for p in ("ordinary",*PROFILES)]
        extra.extend((v["warning"],min(1,v["cooldown"]/10),v["climbing"],
                      any(e["type"]=="REQUEST_HELP" for e in self.social),
                      any(e["type"]=="REQUEST_INFORMATION" for e in self.social),
                      min(1,len(self.belief_evidence)/3)))
        return rows,state,np.asarray(extra,np.float32)

    def suspicion_rows(self,ids,tick):
        rows = []
        for i in ids:
            evidence = [e for e in self.social if e["runner"]==i]
            carry = list(self.carry_watch.get(i,()))
            stationary = bool(carry) and len({q for _,q in carry})<=2
            age = min(1,(tick-self.contacts.get(i,(None,-100))[1])/24)
            rows.append([min(1,len(carry)/12),float(stationary),age,
                         min(1,sum(e["type"]=="REQUEST_HELP" for e in evidence)/3),
                         min(1,sum(e["id"] in self.belief_evidence for e in evidence)/3),
                         min(1,max(0,carry[-1][0]-carry[0][0])/25) if carry else 0])
        return np.asarray(rows,np.float32).reshape(-1,6)

    def pick5(self,v,utterances,tools,ids,model,detector,rng,*,teacher=False,sab=False,
              sampled=False,record_train=False,random_vote=False):
        self.ingest(v)
        risk = self.planning(v)
        if v["warning"]:
            risk[self.position] = max(.11,risk.get(self.position,0))
        for e in self.social:
            if e["type"]=="DANGER_SUSPECTED" and e["cell"] is not None:
                risk[e["cell"]] = max(.13,risk.get(e["cell"],0))
        state_key = (v["night"],v["health"],v["held"],v["unlocked"],bool(v["threats"]),v["acquired"])
        suffix = self.route
        if self.position in suffix:
            suffix = suffix[suffix.index(self.position)+1:]
        self.route = suffix
        blocked = next((p for p in suffix if self.cells[p].wall),None)
        spent_climb_on_route = (v["capability"]=="climber" and not v["climb_available"]
                                and any(manhattan(a,b)>1 for a,b in zip((self.position,*suffix),suffix)))
        rethink = (not v["climbing"] and (self.goal is None or not suffix or blocked is not None
                  or spent_climb_on_route or state_key!=self.context or v["tick"]-self.start>=6 or
                  suffix and manhattan(suffix[0],self.position)>2 or
                  any(e["type"] in ("KEY_FOUND","EXIT_FOUND","REQUEST_HELP") for e in v["social"])))
        self.context = state_key
        goals = self.goals5(v,risk) if rethink or self.goal is None else [self.goal]
        rows,state,extra = self.feature_view(v,goals,risk)
        options, vlen = encode_options(utterances,tools,v,self.position)
        option_mask = np.ones(len(options),bool)
        demo, voice, tool = 0,0,0
        if model is None or teacher or record_train:
            if rethink:
                demo = expert(goals,rows,state,v,rng)
                if sab:
                    demo = saboteur_teacher(goals,v,rng)
            voice = voice_teacher(utterances,v)
            tool = tool_teacher(tools,v,goals[demo],sab)
        if teacher or model is None:
            choice,said,used = demo,voice,tool
        else:
            with torch.inference_mode():
                x = [torch.from_numpy(a) for a in (rows,state,extra,np.ones(len(goals),bool),options,option_mask)]
                logits,_,actions = model(*x)
            choice = select(logits,rng,sampled) if rethink else 0
            said = select(actions[:vlen],rng,sampled)
            used = select(actions[vlen:],rng,sampled)
        if rethink:
            self.previous = self.goal.kind if self.goal else "wait"
            self.goal = goals[choice]
            self.route = self.goal.route
            self.start = v["tick"]
        route = self.route
        boost = 0
        if v["climbing"]:
            move,used = 0,0
        elif route and manhattan(route[0],self.position)==2:
            target = translate(route[0],self.origin)
            planned = next((k for k,t in enumerate(tools) if t==("climb",target)),0)
            # Climbing is an explicit legal traversal selected through the chosen strategic route.
            used = planned or used
            move = 0
        else:
            move = navigate(self.position,route)
            if v["sprint"] and len(route)>1 and manhattan(route[0],route[1])==1:
                boost = navigate(route[0],route[1:])
        if sab and model is None and v["held"] and self.goal.kind=="exit":
            move = 0
        vote = -1
        suspicion = self.suspicion_rows(ids,v["tick"]) if ids else None
        if ids and random_vote:
            vote = int(rng.choice([-1,*ids]))
        elif ids and detector is not None:
            with torch.inference_mode():
                probabilities = detector(torch.from_numpy(suspicion)).sigmoid().numpy()
            ix = int(probabilities.argmax())
            if probabilities[ix]>=.55:
                vote = ids[ix]
        elif ids and sab is False:
            ix = int(suspicion[:,0].argmax())
            if suspicion[ix,0]>=.83 and suspicion[ix,1] and suspicion[ix,5]>=.52:
                vote = ids[ix]
        aim = translate(self.goal.target,self.origin) if self.goal else None
        entry = (rows,state,extra,options,vlen,demo,voice,tool,choice,said,used,rethink) if record_train else None
        halted = translate(blocked,self.origin) if blocked is not None else None
        return Action(move,used,said,vote,aim,boost),entry,suspicion,halted


def encode_options(messages,tools,view,position):
    rows = np.zeros((len(messages)+len(tools),OPTION),np.float32)
    p = view["anchor"]
    for j,m in enumerate(messages):
        rows[j,KINDS.index(m.kind)] = 1.
        distance = 0 if m.cell is None else manhattan(m.cell,p)/12
        rows[j,-8:-2] = [distance,m.relay,m.reply is not None,m.recipient is not None,
                         0 if m.observed is None else min(1,(view["tick"]-m.observed)/20),len(view["team"])/4]
    for j,(kind,target) in enumerate(tools,len(messages)):
        rows[j,len(KINDS)+ABILITIES.index(kind)] = 1.
        rows[j,-2:] = [view["health"]/view["max_health"],bool(view["threats"])]
    return rows,len(messages)


def voice_teacher(utterances,v):
    if len(utterances)<2:
        return 0
    priorities = {"THREAT_REPORT":10,"KEY_FOUND":8,"EXIT_FOUND":8,"KEY_ACQUIRED":7,
                  "EXIT_UNLOCKED":8,"DANGER_SUSPECTED":7,"ACKNOWLEDGE":6,
                  "REQUEST_INFORMATION":5,"REQUEST_HELP":5,"OFFER_HELP":5,"CURRENT_GOAL":3}
    scores = [0]+[priorities.get(m.kind,-1)+6*(m.reply is not None and m.kind!="ACKNOWLEDGE")
                  -2*m.relay for m in utterances[1:]]
    if not v["team"]:
        return 0
    return int(np.argmax(scores))


def tool_teacher(tools,v,goal,sab):
    for i,(kind,target) in enumerate(tools):
        if kind=="hold" and (len(v["team"])>0 or v["health"]<=2):
            return i
        if kind=="accept" and not sab:
            return i
    return 0


def saboteur_teacher(goals,v,rng):
    scores = []
    for g in goals:
        if v["held"]:
            desirability = {"wait":11,"glade":13,"frontier":4,"exit":-20,"key":0,"team":2}[g.kind]
        else:
            desirability = {"wait":2,"glade":9,"frontier":7,"exit":-15,"key":21,"team":6}[g.kind]
        if v["night"] or v["health"]<v["max_health"]:
            desirability += 7*(g.kind=="glade")
        scores.append(desirability-.12*g.cost-5*g.risk+rng.uniform(0,.17))
    return int(np.argmax(scores))
