"""V4 personal navigation and contextual, shared strategy. Input comes exclusively from view()."""
import heapq

import numpy as np
import torch

from .cognition import Cell, action
from .strategic import Goal, Strategy, StrategicMind
from .v4_world import manhattan
from .world import MOVES

KINDS = ("wait","frontier","glade","key","exit","team")
SIGNALS = ("","objective","threat","retreat","intent")
ROOT_CHECKPOINT = "artifacts/v4-training/runner/best.pt"


def translate(a,b):
    return a[0]+b[0],a[1]+b[1]


class Mind4(StrategicMind):
    def __init__(self):
        super().__init__()
        self.anchor = None
        self.origin = None
        self.gates = set()
        self.reports = {}
        self.previous = "wait"
        self.route = ()
        self.goal = None
        self.start = -100
        self.context = None

    def ingest(self,view):
        if self.anchor is None:
            self.anchor = self.origin = view["anchor"]
        self.move((view["anchor"][0]-self.anchor[0],view["anchor"][1]-self.anchor[1]))
        self.anchor = view["anchor"]
        self.visible = {translate(self.position,p) for p in view["tiles"]}
        self.gates.update(frozenset((translate(self.position,a),translate(self.position,b))) for a,b in view["gates"])
        for relative,(wall,feature) in view["tiles"].items():
            p = translate(self.position,relative)
            former = self.cells.get(p)
            if not feature and former and former.feature in ("glade","exit","key"):
                feature = former.feature
                if feature=="key" and (view["acquired"] or relative in view.get("key_sight",())):
                    feature = ""
            self.cells[p] = Cell(wall,feature,view["tick"])
        self.threats = {p:t for p,t in self.threats.items() if view["tick"]-t<=6}
        self.threats.update((translate(self.position,p),view["tick"]) for p in view["threats"])
        self.reports.update(((r.sender,r.kind), (translate(self.position,r.cell),r.tick)) for r in view["reports"])
        self.reports = {key:value for key,value in self.reports.items()
                        if view["tick"]-value[1]<=(60 if key[1] in ("key","exit") else 12)}
        if "key_sight" in view:
            checked={translate(self.position,d) for d in view["key_sight"] if view["tiles"][d][1]!="key"}
            self.reports={key:value for key,value in self.reports.items()
                          if key[1]!="key" or value[0] not in checked}
        # A reconfiguration window may have occurred. No changed cell is revealed.
        if self.context and self.context[0]!=view["night"] and view["night"]:
            self.stale_since = view["tick"]

    def planning(self,view):
        risk = {}
        for p,t in list(self.threats.items())+[(p,t) for (_,kind),(p,t) in self.reports.items() if kind=="threat"]:
            strength = max(0,1-(view["tick"]-t)/8)
            for offset in ((0,0),*MOVES[1:],(0,2),(0,-2),(2,0),(-2,0)):
                q = translate(p,offset)
                risk[q] = max(risk.get(q,0),strength/(1+abs(offset[0])+abs(offset[1])))
        return risk

    def path_tree(self,risk,view):
        parents = {self.position:None}
        costs = {self.position:0.}
        queue = [(0.,self.position)]
        while queue:
            total,p = heapq.heappop(queue)
            if total!=costs[p]:
                continue
            for delta in MOVES[1:]:
                q = translate(p,delta)
                cell = self.cells.get(q)
                if cell is None or cell.wall or not self.crossing(p,q,view,total):
                    continue
                cost = total+1+4.5*risk.get(q,0)+.4*(cell.seen<self.stale_since)
                if cost<costs.get(q,float("inf")):
                    parents[q],costs[q] = p,cost
                    heapq.heappush(queue,(cost,q))
        return parents,costs

    def crossing(self,a,b,view,eta=0):
        if not ((a in self.cells and self.cells[a].feature=="glade") !=
                (b in self.cells and self.cells[b].feature=="glade")):
            return True
        return (frozenset((a,b)) in self.gates and not view["closed"] and
                (view["night"] or not view["scheduled"] or eta<view["left"]))

    def candidates(self,view,risk):
        parents,costs = self.path_tree(risk,view)
        groups = {kind:[] for kind in KINDS}
        peers = {translate(self.position,p) for _,p,_ in view["team"]}
        targets = {p:kind for (_,kind),(p,_) in self.reports.items() if kind in ("key","exit")}
        for p in parents:
            cell = self.cells[p]
            kind = cell.feature or targets.get(p)
            if (kind=="glade" or (kind=="key" and not view["acquired"] and not view["unlocked"]) or
                (kind=="exit" and (view["held"] or view["unlocked"]))):
                groups[kind].append(p)
            if p in peers and p!=self.position:
                groups["team"].append(p)
            if p!=self.position and cell.feature!="glade":
                unknown = sum(translate(p,d) not in self.cells for d in MOVES[1:])
                groups["frontier"].append((p,unknown))
        groups["frontier"].sort(key=lambda pair:(2.1*self.visits.get(pair[0],0)+.075*costs[pair[0]]
                                                  -1.15*pair[1],pair[0]))
        groups["frontier"] = [p for p,_ in groups["frontier"][:8]]
        goals = [Goal("wait",self.position,(),0,risk.get(self.position,0),0)]
        for kind in KINDS[1:]:
            points = groups[kind]
            if kind!="frontier":
                points = sorted(points,key=lambda p:(costs[p],p))[:2]
            for p in points:
                path = self.path(p,parents)
                danger = sum(risk.get(q,0) for q in path)
                stale = sum(self.cells[q].seen<self.stale_since for q in path)/max(1,len(path))
                goals.append(Goal(kind,p,path,costs[p],danger,stale))
        return goals

    def features(self,goals,view,risk):
        intentions = {p for (_,kind),(p,_) in self.reports.items() if kind=="intent"}
        peers = {translate(self.position,p) for _,p,_ in view["team"]}
        rows = []
        for goal in goals:
            p = goal.target
            dy,dx = p[0]-self.position[0],p[1]-self.position[1]
            unknown = sum(translate(p,d) not in self.cells for d in MOVES[1:])
            rows.append([float(goal.kind==k) for k in KINDS]+[
                dy/16,dx/16,len(goal.route)/24,goal.cost/32,goal.risk,goal.stale,
                min(self.visits.get(p,0),5)/5,float(p in peers),float(p in intentions),unknown/4])
        home = min((len(g.route) for g in goals if g.kind=="glade"),default=-1)
        daylight = -1 if view["night"] else view["left"]/40
        state = [view["health"]/2,daylight,float(view["night"]),float(view["unlocked"]),
                 view["remaining"]/360,float(view["held"]),max(risk.get(self.position,0),min(1,sum(risk.values())/8)),
                 len(view["team"])/3,float(view["hunger"])+view["stagger"]/4,home/24,
                 (view["left"]-home)/40 if home>=0 and not view["night"] else -1.]
        state.extend(float(self.previous==k) for k in KINDS)
        state.extend([max((max(0,1-(view["tick"]-t)/12) for (_,k),(_,t) in self.reports.items() if k in labels),default=0)
                      for labels in (("key","exit"),("threat",),("retreat",),("intent",))])
        return np.asarray(rows,np.float32),np.asarray(state,np.float32)

    def pick(self,view,model,rng,collect,sampled):
        self.ingest(view)
        context = (view["night"],view["health"],view["held"],view["unlocked"],
                   bool(view["threats"]),view["acquired"])
        halt = None
        if self.route and self.route[0]==self.position:
            self.route = self.route[1:]
        if self.route and (self.cells[self.route[0]].wall or
                           not self.crossing(self.position,self.route[0],view)):
            halt = self.route[0]
        reconsider = (self.goal is None or halt is not None or context!=self.context or
                      self.route and any(self.cells[p].wall for p in self.route) or
                      view["tick"]-self.start>=6 or (not self.route and view["tick"]>self.start+1))
        self.context = context
        message = ("",self.origin)
        entry = None
        if reconsider:
            risk = self.planning(view)
            goals = self.candidates(view,risk)
            rows,state = self.features(goals,view,risk)
            labels = self.radio_options(view)
            if collect or model is None:
                teacher = expert(goals,rows,state,view,rng)
                radio_teacher = next((j for j in (2,1,3,4) if labels[j]),0) if view["team"] else 0
            if model is None:
                chosen,sent = teacher,radio_teacher
            else:
                odds,value,radio = model(torch.from_numpy(rows),torch.from_numpy(state),torch.ones(len(goals),dtype=torch.bool))
                choices = torch.softmax(odds,dim=-1).numpy()
                signals = torch.softmax(radio.masked_fill(~torch.tensor([bool(x) for x in labels]),-torch.inf),-1).numpy()
                chosen = int(rng.choice(len(choices),p=choices/choices.sum())) if sampled else int(choices.argmax())
                sent = int(rng.choice(len(signals),p=signals/signals.sum())) if sampled else int(signals.argmax())
            selected = goals[chosen]
            self.previous = self.goal.kind if self.goal else "wait"
            self.goal,self.route,self.start = selected,selected.route,view["tick"]
            if sent:
                kind,p = labels[sent]
                message = kind,translate(p if sent!=4 else selected.target,self.origin)
            if collect:
                entry = (rows,state,teacher,np.asarray([bool(x) for x in labels]),radio_teacher)
        return action(self.position,self.route), message, entry, None if halt is None else translate(halt,self.origin)

    def radio_options(self,view):
        objective = next(((feature,translate(self.position,p)) for p,(_,feature) in view["tiles"].items()
                          if feature in ("key","exit")),None)
        threat = ("threat",translate(self.position,view["threats"][0])) if view["threats"] else None
        retreat = ("retreat",self.position) if view["left"]<10 else None
        return (("silence",self.position),objective,threat,retreat,("intent",self.position))


def expert(goals,rows,state,view,rng):
    """Scripted information-matched teacher, used for labels and a named browser baseline."""
    health,_,night,_,_,_,danger,_,_,home,margin = state[:11]
    hungry = view["hunger"]
    home_goal = any(g.kind=="glade" for g in goals)
    need_shelter = (health<.75 and not hungry) or danger>.57
    scores = []
    for goal,features in zip(goals,rows):
        kind = goal.kind
        if kind=="exit":
            score = 21.
        elif kind=="key":
            score = 18.
        elif kind=="glade":
            score = 19. if need_shelter and (night or 0<=margin<.28) else -5.
        elif kind=="frontier":
            score = (8.+2.6*features[-1]-8*features[12]-1.4*features[-2]
                     +rng.uniform(0,.32))
        elif kind=="wait":
            score = 10. if night and home==0 else -4.
        else:
            score = -2.
        if need_shelter and home_goal and goal.kind in ("exit","key") and goal.risk>.35:
            score -= 6
        score -= .16*len(goal.route)+(5. if health<.75 else 3.8)*goal.risk
        scores.append(score)
    return int(np.argmax(scores))


def load_v4(path):
    model = Strategy()
    data = torch.load(path,map_location="cpu",weights_only=True)
    if data.get("world_version")!=4:
        raise ValueError("This checkpoint requires the legacy arena")
    model.load_state_dict(data["model"])
    return model.eval()


def transfer_v3(path):
    """Retain contextual processing. Reset the mission-specific columns and radio head."""
    from .v3 import load_model
    prior = load_model(path)
    model = Strategy()
    fresh = model.state_dict()
    state = prior.state_dict()
    for name in ("embed.0.weight","context.0.weight","radio.weight","radio.bias","value.weight","value.bias"):
        previous = state[name].clone()
        if name=="embed.0.weight":
            previous[:,[3,5]] = fresh[name][:,[3,5]]
        elif name=="context.0.weight":
            previous[:,[100,101,104,110,112]] = fresh[name][:,[100,101,104,110,112]]
        else:
            previous = fresh[name]
        state[name] = previous
    model.load_state_dict(state)
    return model
