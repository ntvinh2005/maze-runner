"""V4 rules and authoritative grid. Legacy World and its replays are independent."""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np

from .v4_layout import earliest, flood, floor, gate_edges, generate, neighbors
from .world import MOVES


@dataclass(frozen=True)
class Rules4:
    size: int = 31
    days: int = 5
    ticks: int = 72
    daylight: int = 48
    gates: bool = True
    day_creatures: int = 2
    night_creatures: int = 4
    food: bool = False
    budget: int = 3
    edit_cost: float = .025
    health: int = 2
    sensing: int = 5

    allowed_sizes = (13,17,25,31)
    max_cycle = 160

    def __post_init__(self):
        if (self.size not in self.allowed_sizes or not 1 <= self.days <= 10 or
            not 4 <= self.daylight <= self.ticks <= self.max_cycle or self.ticks-self.daylight < 1 or
            min(self.day_creatures,self.night_creatures,self.budget) < 0 or
            self.day_creatures+self.night_creatures > 10 or self.health < 1):
            raise ValueError("Invalid V4 scenario settings")

    @property
    def horizon(self):
        return self.days*self.ticks


@dataclass
class Creature:
    id: int
    pos: tuple
    nocturnal: bool
    state: str = "patrol"
    target: int | None = None
    last: tuple | None = None
    seen: int = -100


@dataclass(frozen=True)
class Report:
    sender: int
    kind: str
    cell: tuple
    tick: int


class World4:
    def __init__(self,rules,seed):
        self.rules = rules
        self.seed = seed
        self.layout = self.build_layout()
        self.board = self.layout.board.copy()
        self.gate_edges = gate_edges(self.layout)
        self.protected = {self.layout.key,self.layout.exit,*self.layout.starts,
                          *(p for edge in self.layout.gates for p in edge)}
        self.positions = self.start_positions()
        self.key = self.layout.key
        self.carrier = None
        self.opened = False
        self.escaped = [False]*len(self.positions)
        self.health = [rules.health]*len(self.positions)
        self.stagger = [0]*len(self.positions)
        self.tick = 0
        self.budget = rules.budget
        self.done = False
        self.rng = np.random.default_rng(seed+117)
        self.creatures = []
        self.events = []
        self.inboxes = [[] for _ in self.positions]
        self.food = 8
        self.hungry = False
        self.discovered = [set() for _ in self.positions]
        self.spawn(rules.day_creatures,False)
        self.initial = self.snapshot()

    def build_layout(self):
        return generate(self.rules.size,self.seed)

    def start_positions(self):
        return list(self.layout.starts)

    @property
    def phase(self):
        return self.tick % self.rules.ticks

    @property
    def night(self):
        return self.phase >= self.rules.daylight

    @property
    def opportunity(self):
        return self.tick == 0 or self.phase == self.rules.daylight

    def event(self,kind,**details):
        self.events.append(dict(tick=self.tick,kind=kind,**details))

    def active(self,i):
        return self.health[i]>0 and not self.escaped[i]

    def home(self,p):
        return int(self.layout.zones[p])==0

    def edge(self,a,b,creature=False):
        if not floor(self.board,b):
            return False
        if creature and self.home(b):
            return False
        return not (self.night and self.rules.gates and frozenset((a,b)) in self.gate_edges)

    def vision(self,a,b,limit):
        """Conservative grid ray. A corner crossing needs both flank cells open."""
        dy,dx = b[0]-a[0],b[1]-a[1]
        distance = max(abs(dy),abs(dx))
        if abs(dy)+abs(dx)>limit:
            return False
        previous = a
        for j in range(1,distance+1):
            q = round(a[0]+dy*j/distance), round(a[1]+dx*j/distance)
            if not self.edge(previous,q):
                return False
            if previous[0]!=q[0] and previous[1]!=q[1]:
                if not all(self.edge(previous,flank) and self.edge(flank,q)
                           for flank in ((previous[0],q[1]),(q[0],previous[1]))):
                    return False
            previous = q
        return True

    def spawn(self,count,nocturnal):
        available = [(int(y),int(x)) for y,x in np.argwhere(self.board)
                     if not self.home((y,x)) and int(self.layout.zones[y,x])>=2
                     and all(manhattan((y,x),p)>=4 for p in self.positions)
                     and all(a.pos!=(y,x) for a in self.creatures)]
        if not available:
            return
        choices = self.rng.choice(len(available),min(count,len(available)),replace=False)
        for i,j in enumerate(choices):
            uid = (self.rules.day_creatures if nocturnal else 0)+i
            self.creatures.append(Creature(uid,available[int(j)],nocturnal))
            if self.tick:
                self.event("spawn",creature=uid,cell=available[int(j)])

    def hunt(self):
        for beast in self.creatures:
            if not self.creature_free(beast):
                continue
            sensing,search,patrol,chase = self.creature_timing(beast)
            detectable = [(manhattan(beast.pos,p),i) for i,p in enumerate(self.positions)
                          if self.active(i) and not self.home(p)
                          and self.vision(beast.pos,p,sensing)]
            previous = beast.state
            if detectable:
                i = min(detectable)[1]
                if beast.state not in ("detect","chase") or beast.target!=i:
                    beast.state = "detect"
                    self.event("detect",creature=beast.id,runner=i,cell=beast.pos)
                else:
                    beast.state = "chase"
                beast.target,beast.last,beast.seen = i,self.positions[i],self.tick
            elif beast.last is not None and self.tick-beast.seen<=search:
                beast.state = "search"
                if previous!="search":
                    self.event("search",creature=beast.id,cell=beast.last)
                    self.creature_lost_sight(beast)
            else:
                beast.state,beast.target,beast.last = "patrol",None,None
            period = chase if beast.state in ("detect","chase") else patrol
            if (self.tick+beast.id)%period==0:
                legal = [q for q in neighbors(beast.pos) if self.edge(beast.pos,q,creature=True)]
                if legal:
                    beast.pos = self.creature_step(beast,legal)
            for i in range(len(self.positions)):
                self.contact(i,beast)
            self.creature_extra_step(beast)

    def creature_step(self,beast,legal):
        if beast.last is not None and beast.last!=beast.pos:
            ds=flood(self.board,beast.last,lambda a,b:self.edge(a,b,creature=True))
            return min(legal,key=lambda q:ds.get(q,self.rules.size**2))
        return legal[int(self.rng.integers(len(legal)))]

    def creature_extra_step(self,beast):
        pass

    def creature_lost_sight(self,beast):
        pass

    def creature_free(self,beast):
        return True

    def creature_timing(self,beast):
        return self.rules.sensing,8,3,2

    def contact(self,i,beast):
        p = self.positions[i]
        if self.active(i) and p==beast.pos and not self.stagger[i]:
            self.health[i] -= 1
            self.stagger[i] = 4 if self.hungry else 3
            self.event("hit",runner=i,creature=beast.id,cell=p)
            if not self.active(i):
                self.drop_on_elimination(i)
                self.event("eliminated",runner=i,cell=p)

    def ground_keys(self):
        return () if self.key is None else (self.key,)

    def has_key(self,i):
        return self.carrier==i

    def all_keys_held(self):
        return self.carrier is not None

    def drop_on_elimination(self,i):
        if self.has_key(i) and not self.opened:
            self.carrier,self.key = None,self.positions[i]
            self.event("key_drop",runner=i,cell=self.key)

    def time_witness(self,board):
        active = [i for i in range(len(self.positions)) if self.active(i)]
        if not active:
            return math.inf
        finish = [earliest(board,self.positions[i],self.tick,self.rules,self.gate_edges,
                           self.layout.exit)[0].get(self.layout.exit,math.inf) for i in active]
        if self.opened:
            return max(finish)
        times = []
        grounded = self.ground_keys()
        for i,escape_time in zip(active,finish):
            if self.has_key(i):
                times.append(escape_time)
                continue
            for key in grounded:
                arrival = earliest(board,self.positions[i],self.tick,self.rules,self.gate_edges,
                                   key)[0].get(key)
                if arrival is not None:
                    times.append(earliest(board,key,arrival,self.rules,self.gate_edges,
                                          self.layout.exit)[0].get(self.layout.exit,math.inf))
        return max(max(finish),min(times,default=math.inf))

    def options(self):
        if not self.budget or not self.opportunity:
            return [None]
        occupied = self.protected | {p for i,p in enumerate(self.positions) if self.active(i)}
        occupied.update(b.pos for b in self.creatures)
        occupied.update(self.ground_keys())
        closed = [p for p in self.layout.slots if not self.board[p]]
        opened = [p for p in self.layout.slots if self.board[p] and p not in occupied]
        if not closed or not opened:
            return [None]
        rng = np.random.default_rng(self.seed+1597*self.tick)
        pairs = list(product(closed,opened))
        base = self.time_witness(self.board)
        options = [None]
        # Bounded candidate work. A swap preserves the cycle count when it preserves connectivity.
        for index in rng.permutation(len(pairs))[:56]:
            a,b = pairs[index]
            changed = self.board.copy()
            changed[a],changed[b] = 1,0
            if len(flood(changed,self.positions[next(i for i in range(len(self.positions)) if self.active(i))]))!=int(changed.sum()):
                continue
            limit = self.rules.horizon if base<=self.rules.horizon else base
            if self.time_witness(changed)<=limit:
                options.append((a,b))
                if len(options)==11:
                    break
        return options

    def edit(self,pair,legal):
        if pair is None:
            return
        if pair not in legal:
            raise ValueError("Illegal corridor reconfiguration")
        a,b = pair
        self.board[a],self.board[b] = 1,0
        self.budget -= 1
        self.event("shift",opened=a,closed=b,cost=self.rules.edit_cost)

    def view(self,i,radius=3,sight=6):
        """Spawn-relative input is derived by controllers from odometry and this local crop."""
        p = self.positions[i]
        tiles = {}
        keys = self.ground_keys()
        for dy,dx in product(range(-radius,radius+1),repeat=2):
            q = p[0]+dy,p[1]+dx
            if not 0<=q[0]<self.rules.size or not 0<=q[1]<self.rules.size:
                continue
            feature = "glade" if self.home(q) else ""
            # Geometry is a radius-three proximity scan. Entities require an open sightline.
            if (q in keys or q==self.layout.exit) and self.vision(p,q,sight):
                feature = "key" if q in keys else "exit"
            tiles[dy,dx] = (not floor(self.board,q),feature)
        visible = lambda q:self.vision(p,q,sight)
        offset = lambda q:(q[0]-p[0],q[1]-p[1])
        return dict(tiles=tiles, threats=[offset(b.pos) for b in self.creatures if visible(b.pos)],
                    team=[(j,offset(q),self.has_key(j)) for j,q in enumerate(self.positions)
                          if j!=i and self.active(j) and visible(q)],
                    reports=list(self.inboxes[i]),
                    gates=[(offset(a),offset(b)) for a,b in self.layout.gates
                           if offset(a) in tiles and offset(b) in tiles],
                    anchor=p, tick=self.tick, night=self.night, closed=self.night and self.rules.gates,
                    left=(self.rules.ticks if self.night else self.rules.daylight)-self.phase,
                    remaining=self.rules.horizon-self.tick, health=self.health[i], stagger=self.stagger[i],
                    held=self.has_key(i), acquired=self.all_keys_held(), unlocked=self.opened,
                    hunger=self.hungry)

    def step(self,moves,messages):
        if self.done:
            raise ValueError("Match has ended")
        old_positions = self.positions.copy()
        old_night = self.night
        self.inboxes = [[] for _ in moves]
        for i,(kind,cell) in enumerate(messages):
            if not kind or not self.active(i):
                continue
            for j,p in enumerate(old_positions):
                if j!=i and self.active(j) and manhattan(old_positions[i],p)<=2:
                    self.inboxes[j].append(Report(i,kind,cell,self.tick))
                    self.event("radio",runner=i,receiver=j,message=kind,cell=cell)
        for i,move in enumerate(moves):
            if not self.active(i):
                continue
            if self.stagger[i]:
                self.stagger[i] -= 1
                if self.stagger[i]%2==0:
                    continue
            dy,dx = MOVES[move]
            p = self.positions[i]
            q = p[0]+dy,p[1]+dx
            if self.edge(p,q):
                self.positions[i] = q
        for i,p in enumerate(self.positions):
            self.inboxes[i] = [Report(r.sender,r.kind,(r.cell[0]-p[0],r.cell[1]-p[1]),r.tick)
                               for r in self.inboxes[i]]
        self.tick += 1
        for i,p in enumerate(self.positions):
            if not self.active(i):
                continue
            if self.carrier is None and p==self.key:
                self.key,self.carrier = None,i
                self.event("key_acquired",runner=i,cell=p)
            if p==self.layout.exit:
                if self.carrier==i and not self.opened:
                    self.opened = True
                    self.event("exit_unlocked",runner=i,cell=p)
                if self.opened:
                    self.escaped[i] = True
                    self.event("escape",runner=i,cell=p)
        for i,p in enumerate(self.positions):
            if not self.active(i):
                continue
            for mark,q in (("key",self.key),("exit",self.layout.exit)):
                if q is not None and mark not in self.discovered[i] and max(abs(p[0]-q[0]),abs(p[1]-q[1]))<=3 and self.vision(p,q,6):
                    self.discovered[i].add(mark)
                    self.event(mark+"_discovered",runner=i,cell=q)
        if self.night!=old_night:
            self.event("sunset" if self.night else "dawn")
            if self.night:
                outside = [i for i,p in enumerate(self.positions) if self.active(i) and not self.home(p)]
                self.event("gates_closed" if self.rules.gates else "night",outside=outside)
                self.spawn(self.rules.night_creatures,True)
            else:
                self.creatures = [b for b in self.creatures if not b.nocturnal]
                if self.rules.gates:
                    self.event("gates_open")
                if self.rules.food:
                    box = self.tick//self.rules.ticks%2==0
                    self.food = min(12,self.food+2+3*box)
                    demand = sum(self.active(i) for i in range(len(self.positions)))
                    self.hungry = self.food<demand
                    self.food = max(0,self.food-demand)
                    self.event("supply",food=self.food,box=box,shortage=self.hungry)
                for i,p in enumerate(self.positions):
                    if self.active(i) and self.home(p) and not self.hungry:
                        self.health[i] = self.rules.health
        self.hunt()
        if all(self.escaped):
            self.event("team_escape",cell=self.layout.exit)
            self.done = True
        elif self.tick>=self.rules.horizon or not any(self.active(i) for i in range(len(self.positions))):
            self.event("timeout" if self.tick>=self.rules.horizon else "team_defeat")
            self.done = True

    def snapshot(self):
        return dict(tick=self.tick, positions=self.positions.copy(), health=self.health.copy(),
                    stagger=self.stagger.copy(), escaped=self.escaped.copy(), night=self.night,
                    gates=self.night and self.rules.gates, key=self.key, carrier=self.carrier, open=self.opened,
                    budget=self.budget, food=self.food if self.rules.food else None,
                    creatures=[dict(id=b.id,pos=b.pos,state=b.state,target=b.target) for b in self.creatures])


def manhattan(a,b):
    return abs(a[0]-b[0])+abs(a[1]-b[1])
