"""Headless, seeded world and constructive fixed-topology feasibility guard."""
from collections import deque
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from . import radio

STAY, NORTH, SOUTH, EAST, WEST = MOVES = ((0,0),(-1,0),(1,0),(0,1),(0,-1))
WALL, FLOOR, GLADE, GATE, EXIT = range(5)
CHANNELS, SCALARS = 9, 7 + 4 * 4
ADMIN_FEATURES = 10


@dataclass(frozen=True)
class Rules:
    size: int = 21
    runners: int = 4
    days: int = 4
    ticks: int = 128
    artifacts: int = 2
    puzzle: bool = True
    budget: int = 3
    candidates: int = 16
    edit_cost: float = .025
    edit_interval: int = 0
    communication: bool = False
    signal_radius: int = -1
    radio_memory: int = 0
    radio_intentions: bool = False
    family: str = "mixed"
    shaping: float = 0
    gamma: float = .995
    patrols: int = 0
    patrol_period: int = 3
    patrol_radius: int = 5
    patrol_roam: bool = False
    patrol_sight: int = 5
    patrol_stagger: int = 2
    night_ticks: int = 0
    night_patrols: int = 0
    runner_health: int = 0
    survival_curriculum: bool = False

    def __post_init__(self):
        if (self.size < 9 or self.size % 2 == 0 or not 1 <= self.runners <= 4
                or self.puzzle and self.runners < 2 or self.days < 1 or self.ticks < 1
                or not 0 <= self.artifacts <= 2 or self.budget < 0 or self.candidates < 1
                or self.family not in {"mixed", "rooms", "maze"}
                or not 0 <= self.patrols <= 6
                or not 0 <= self.night_ticks < self.ticks
                or not 0 <= self.night_patrols <= 12
                or (self.night_patrols and not self.night_ticks)
                or self.runner_health < 0
                or self.edit_interval < 0
                or not 0 <= self.radio_memory <= 64
                or (self.radio_memory and (not self.communication or self.signal_radius < 0))
                or (self.radio_intentions and not self.radio_memory)
                or (self.survival_curriculum and not self.night_ticks)
                or min(self.patrol_period, self.patrol_radius, self.patrol_sight, self.patrol_stagger) < 1):
            raise ValueError("Unsupported world configuration")

    @property
    def horizon(self):
        return self.days * self.ticks


def adjacent(p):
    y, x = p
    return ((y+dy, x+dx) for dy, dx in MOVES[1:])


def distances(board, goal, unlocked=False):
    """Shortest distances and next move toward goal, with the gate state applied."""
    walkable = (board != WALL) if unlocked else ((board > WALL) & (board < GATE))
    rows = walkable.tolist()
    distance = {goal: 0}
    direction = {}
    queue = deque([goal])
    n = len(board)
    while queue:
        y, x = point = queue.popleft()
        next_distance = distance[point] + 1
        for move, (dy, dx) in enumerate(MOVES[1:], 1):
            row, col = target = y + dy, x + dx
            if 0 <= row < n and 0 <= col < n and rows[row][col] and target not in distance:
                distance[target] = next_distance
                direction[target] = (0, 2, 1, 4, 3)[move]
                queue.append(target)
    return distance, direction


def generate(rules, seed):
    rng = np.random.default_rng(seed)
    n = rules.size
    board = np.zeros((n,n), dtype=np.uint8)
    rooms = rules.family == "rooms" or rules.family == "mixed" and seed % 3 == 0
    stack = [(1,1)]
    board[1,1] = FLOOR
    while stack:
        y,x = stack[-1]
        neighbors = [(y+2*dy,x+2*dx) for dy,dx in MOVES[1:]
                     if 0 < y+2*dy < n-1 and 0 < x+2*dx < n-1
                     and not board[y+2*dy,x+2*dx]]
        if not neighbors:
            stack.pop()
            continue
        a,b = neighbors[int(rng.integers(len(neighbors)))]
        board[a,b] = board[(a+y)//2,(b+x)//2] = FLOOR
        stack.append((a,b))
    slots = [(y,x) for y in range(1,n-1) for x in range(1,n-1) if (y+x)%2]
    for i in rng.permutation(len(slots))[:int(len(slots)*(.73 if rooms else .28))]:
        board[slots[i]] = FLOOR
    if rooms:
        for y in range(2,n-2,4):
            for x in range(2,n-2,4):
                board[y:y+2,x:x+2] = FLOOR
    m = n//2
    board[m-1:m+2,m-1:m+2] = GLADE
    side = int(rng.integers(4))
    a = int(rng.choice(np.arange(1,n-3,2)))
    gate, exit_ = ((a,0),(a+1,0))
    for _ in range(side):
        gate, exit_ = tuple((x,n-1-y) for y,x in (gate,exit_))
    board[gate], board[exit_] = GATE, EXIT
    # The exit has exactly one entry, via the gate.
    for p in adjacent(exit_):
        if 0 <= p[0] < n and 0 <= p[1] < n and p != gate:
            board[p] = WALL
    objective_cells = [tuple(map(int,p)) for p in np.argwhere(board == FLOOR)]
    rng.shuffle(objective_cells)
    starts = [(m,m),(m-1,m),(m,m-1),(m+1,m)]
    rng.shuffle(starts)
    return (board, starts[:rules.runners], objective_cells[:rules.artifacts],
            objective_cells[rules.artifacts:rules.artifacts+2] if rules.puzzle else [],
            gate, exit_, tuple(slots))


class World:
    def __init__(self, rules, seed):
        self.rules = rules
        # Deterministic rejection sampling for short custom horizons.
        for attempt in range(32):
            candidate = seed + attempt * 1000003
            (self.board, self.positions, artifacts, self.plates,
             self.gate, self.exit, self.slots) = generate(rules, candidate)
            self.seed = seed
            self.initial_artifacts = tuple(artifacts)
            self.artifacts = set(artifacts)
            self.solved = not rules.puzzle
            self.escaped = [False] * rules.runners
            self.health = [rules.runner_health] * rules.runners
            if self.structural(self.board) and self.witness()[0] <= rules.horizon:
                break
        else:
            raise ValueError("No feasible maze found for this configuration and horizon")
        self.tick = 0
        self.done = False
        self.budget = rules.budget
        self.needs_admin = True
        self.events = []
        self.messages = np.zeros((rules.runners, rules.runners), dtype=np.int64)
        self.signals = np.zeros(rules.runners, dtype=np.int64)
        self.inboxes = [{} for _ in range(rules.runners)]
        self.edits = self.invalid_edits = 0
        self.team_return = 0.
        self.reward_components = dict.fromkeys(("terminal","potential","damage","shelter"),0.)
        self.admin_return = 0.
        self._choices = None
        self.protected = set(self.plates) | self.artifacts | {self.gate, self.exit}
        self.patrols = []
        self.stagger_until = [0] * rules.runners
        if rules.patrols:
            from .patrol import spawn
            self.patrols = spawn(self)

    @property
    def open(self):
        return self.solved and not self.artifacts

    @property
    def won(self):
        return all(self.escaped)

    @property
    def night(self):
        return bool(self.rules.night_ticks and
                    self.tick % self.rules.ticks >= self.rules.ticks-self.rules.night_ticks)

    @property
    def phase_clock(self):
        phase = self.tick % self.rules.ticks
        if not self.rules.night_ticks:
            return phase/self.rules.ticks
        if self.night:
            return -(self.rules.ticks-phase)/self.rules.ticks
        return (self.rules.ticks-self.rules.night_ticks-phase)/self.rules.ticks

    def eliminated(self, runner):
        return bool(self.rules.runner_health and not self.health[runner])

    def active(self, runner):
        return not self.escaped[runner] and not self.eliminated(runner)

    def event(self, kind, **payload):
        self.events.append(dict(tick=self.tick, kind=kind, **payload))

    def structural(self, board):
        floor = tuple(map(int, np.argwhere(board == GLADE)[0]))
        connected, _ = distances(board, floor)
        unlocked, _ = distances(board, self.exit, True)
        return len(connected) == int(np.count_nonzero((board > WALL) & (board < GATE))) and floor in unlocked

    def witness(self, board=None):
        """Construct a plan: serial shortest artifact trips, parallel plate pair, parallel exit."""
        board = self.board if board is None else board
        positions = self.positions.copy()
        active = [i for i in range(self.rules.runners) if self.active(i)]
        if not active:
            return 0, {}
        remaining = set(self.artifacts)
        elapsed = 0
        first = None
        while remaining:
            options = []
            for goal in sorted(remaining):
                dist, directions = distances(board, goal)
                options.extend((dist[p], i, goal, directions) for i in active if (p:=positions[i]) in dist)
            if not options:
                return float("inf"), {}
            length,i,goal,directions = min(options, key=lambda item:item[:3])
            if length and first is None:
                first = {i:directions[positions[i]]}
            positions[i] = goal
            remaining.remove(goal)
            elapsed += max(1,length)
        if not self.solved:
            (da,ma),(db,mb) = (distances(board,p) for p in self.plates)
            pairs = [(max(da[positions[i]],db[positions[j]]), i,j)
                     for i,j in permutations(active,2) if positions[i] in da and positions[j] in db]
            if not pairs:
                return float("inf"), {}
            length,i,j = min(pairs)
            if first is None:
                first = {i: ma.get(positions[i],0), j: mb.get(positions[j],0)}
            positions[i],positions[j] = self.plates
            elapsed += max(1,length)
        dist, directions = distances(board, self.exit, True)
        if any(positions[i] not in dist for i in active):
            return float("inf"), {}
        if first is None:
            first = {i:directions.get(positions[i],0) for i in active}
        return elapsed + max(dist[positions[i]] for i in active), first

    def choices(self):
        if self._choices is not None:
            return self._choices
        choices = [None]
        if self.needs_admin and self.budget:
            before,_ = self.witness()
            remaining = self.rules.horizon-self.tick
            if before <= remaining:
                occupied = {p for i,p in enumerate(self.positions) if self.active(i)}
                occupied.update(p.position for p in self.patrols)
                opens = [p for p in self.slots if self.board[p] == WALL and p not in self.protected
                         and all(abs(p[0]-q[0])+abs(p[1]-q[1])>1 for q in (self.gate,self.exit))]
                closes = [p for p in self.slots if self.board[p] == FLOOR and p not in self.protected
                          and p not in occupied]
                rng = np.random.default_rng([self.seed,self.tick])
                pairs = [(opens[k//len(closes)], closes[k%len(closes)])
                         for k in rng.permutation(len(opens)*len(closes))[:self.rules.candidates*5]]
                for opened, closed in pairs:
                    board = self.board.copy()
                    board[opened],board[closed] = FLOOR,WALL
                    if self.structural(board) and self.witness(board)[0] <= remaining:
                        choices.append((opened,closed))
                    if len(choices) > self.rules.candidates:
                        break
        self._choices = choices
        return choices

    def administer(self, action):
        if not self.needs_admin or self.done:
            raise RuntimeError("No Administrator decision pending")
        choices = self.choices()
        if not 0 <= action < len(choices):
            self.invalid_edits += 1
            self.event("invalid_edit", action=int(action))
            action = 0
        self.event("decision", action=int(action), legal=len(choices), choices=choices)
        cost = 0.
        if action:
            opened,closed = choices[action]
            self.board[opened],self.board[closed] = FLOOR,WALL
            self.budget -= 1
            self.edits += 1
            cost = self.rules.edit_cost
            self.event("shift", opened=opened, closed=closed, cost=cost)
        self.admin_return -= cost
        self.needs_admin = False
        self._choices = None
        return -cost

    def potential(self):
        if self.done or not self.rules.shaping:
            return 0.
        if self.rules.survival_curriculum:
            active = [p for i,p in enumerate(self.positions) if self.active(i)]
            if self.artifacts and active:
                distance = min(distances(self.board,relic)[0][p] for p in active for relic in self.artifacts)
                approach = .25/(1+distance/4)
            elif self.open:
                route,_ = distances(self.board,self.exit,True)
                approach = (.4*sum(1/(1+route[p]/4) for p in active)
                            + .55*sum(self.escaped))/self.rules.runners
            else:
                approach = 0.
            return .35*(len(self.initial_artifacts)-len(self.artifacts)) + approach
        if not self.rules.artifacts and not self.rules.puzzle:
            distance,_ = distances(self.board,self.exit,True)
            return sum(1/(1+distance[p]/4) for i,p in enumerate(self.positions) if self.active(i))/len(self.positions)
        return (.25*(len(self.initial_artifacts)-len(self.artifacts))
                + .35*int(self.rules.puzzle and self.solved) + .6*sum(self.escaped)/self.rules.runners)

    def step(self, movements, messages=None, intervention="normal", *, intentions=None):
        if self.needs_admin or self.done:
            raise RuntimeError("World is awaiting an Administrator decision or has terminated")
        if len(movements) != self.rules.runners:
            raise ValueError("Expected one movement per Runner")
        phi = self.potential()
        reports = radio.capture(self,messages,intentions) if self.rules.radio_memory else None
        was_night = self.night
        alive_before = sum(self.health) if self.rules.survival_curriculum else 0
        self.tick += 1
        for i,(y,x) in enumerate(self.positions):
            move = int(movements[i])
            if not self.active(i) or self.tick <= self.stagger_until[i] or not 0 <= move < len(MOVES):
                continue
            dy,dx = MOVES[move]
            p = (y+dy,x+dx)
            if (0 <= p[0] < len(self.board) and 0 <= p[1] < len(self.board)
                    and self.board[p] and (self.board[p] < GATE or self.open)):
                self.positions[i] = p
        active = {p:i for i,p in reversed(list(enumerate(self.positions))) if self.active(i)}
        for p in sorted(self.artifacts & active.keys()):
            self.artifacts.remove(p)
            self.event("artifact", runner=active[p], cell=p)
        if not self.solved and all(p in active for p in self.plates):
            self.solved = True
            self.event("puzzle", runners=[active[p] for p in self.plates], cells=self.plates)
        if self.open:
            for i,p in enumerate(self.positions):
                if self.active(i) and p == self.exit:
                    self.escaped[i] = True
                    self.event("escape", runner=i)
        if self.patrols:
            from .patrol import advance
            advance(self)
        self.messages.fill(0)
        self.signals.fill(0)
        if reports is not None:
            radio.deliver(self,reports,intervention)
        elif self.rules.communication and messages is not None:
            self.signals[:] = np.asarray(messages).clip(0,3)
            self.signals[[not self.active(i) for i in range(self.rules.runners)]] = 0
        if reports is None and intervention != "disabled":
            for i,p in enumerate(self.positions):
                for j,q in enumerate(self.positions):
                    if i != j and (self.rules.signal_radius < 0 or (
                            self.active(i) and sum(abs(a-b) for a,b in zip(p,q)) <= self.rules.signal_radius)):
                        self.messages[i,j] = self.signals[j]
                if intervention == "shuffled":
                    peers = [j for j in range(self.rules.runners) if j != i]
                    if peers:
                        rng = np.random.default_rng([self.seed,self.tick,i])
                        self.messages[i,peers] = rng.permutation(self.messages[i,peers])
        exhausted = not any(self.active(i) for i in range(self.rules.runners))
        self.done = self.won or self.tick >= self.rules.horizon or exhausted
        if self.done:
            if self.won:
                self.event("team_escape")
            elif exhausted and self.tick < self.rules.horizon:
                self.event("team_defeat")
            else:
                self.event("timeout")
        elif self.rules.night_ticks:
            if self.night and not was_night:
                from .patrol import spawn
                self.patrols.extend(spawn(self, self.rules.night_patrols))
                self.event("night")
                self._choices = None
                self.needs_admin = True
            elif was_night and not self.night:
                del self.patrols[self.rules.patrols:]
                self.event("dawn")
        elif self.tick % self.rules.ticks == 0:
            self._choices = None
            self.needs_admin = True
            self.event("night")
        if not self.done and self.rules.edit_interval and self.budget and self.tick % self.rules.edit_interval==0:
            self._choices = None
            self.needs_admin = True
        base = float(1 if self.won else -1) if self.done else 0.
        potential_reward = self.rules.shaping*(self.rules.gamma*self.potential()-phi)
        reward = base + potential_reward
        self.reward_components["terminal"] += base
        self.reward_components["potential"] += potential_reward
        if self.rules.survival_curriculum:
            damage = .15*(alive_before-sum(self.health))
            reward -= damage
            self.reward_components["damage"] -= damage
            if self.night and not was_night:
                sheltered = sum(self.active(i) and self.board[p]==GLADE for i,p in enumerate(self.positions))
                shelter = .08*sheltered/self.rules.runners
                reward += shelter
                self.reward_components["shelter"] += shelter
        self.team_return += reward
        self.admin_return -= base
        return reward, -base

    def local(self):
        n = self.rules.runners
        spatial = np.zeros((n,CHANNELS,7,7),np.float32)
        scalar = np.zeros((n,SCALARS),np.float32)
        pad = np.pad(self.board,3)
        for i,(y,x) in enumerate(self.positions):
            crop = pad[y:y+7,x:x+7]
            spatial[i,0] = (crop == WALL) | ((crop >= GATE) & ~np.bool_(self.open))
            for ch,tile in ((1,GLADE),(2,GATE),(3,EXIT)):
                spatial[i,ch] = crop == tile
            for ch, points in ((4,self.artifacts),(5,self.plates),
                               (6,[p for j,p in enumerate(self.positions) if j != i and self.active(j)])):
                for a,b in points:
                    if abs(a-y)<=3 and abs(b-x)<=3:
                        spatial[i,ch,a-y+3,b-x+3] = 1
            spatial[i,7,3,3] = 1
            spatial[i,8] = crop != WALL
            for patrol in self.patrols:
                a,b = patrol.position
                if abs(a-y)<=3 and abs(b-x)<=3:
                    spatial[i,8,a-y+3,b-x+3] = -1
            if self.tick < self.stagger_until[i]:
                spatial[i,7,3,3] = -1
            scalar[i,:7] = (1-self.tick/self.rules.horizon, len(self.artifacts)/2,self.solved,
                             self.open,sum(self.escaped)/n,not self.active(i),
                             self.phase_clock)
            # Relative message slots exclude the receiving agent itself.
            if self.rules.communication:
                for k,j in enumerate((i+offset)%n for offset in range(1,n)):
                    message = int(self.messages[i,j])
                    scalar[i,7+4*k+(message if message<4 else 0)] = 1
                    if self.rules.radio_memory:
                        for kind in range(1,4):
                            report = self.inboxes[i].get((j,kind))
                            if report is not None:
                                strength = 1-(self.tick-report.tick-1)/self.rules.radio_memory
                                scalar[i,7+4*k+kind] = max(scalar[i,7+4*k+kind],strength)
                                if report.cell is not None and max(abs(report.cell[0]-y),abs(report.cell[1]-x))<=3:
                                    a,b = report.cell
                                    if (a,b)!=(y,x):
                                        marker = .4 if kind==1 else -.4
                                        spatial[i,7,a-y+3,b-x+3] = marker*strength
        return spatial, scalar

    def local_reports(self):
        """Delivered packets in each receiver's current local coordinate frame."""
        return [[radio.Report(r.kind,r.sender,r.tick,
                              None if r.cell is None else (r.cell[0]-y,r.cell[1]-x))
                 for r in inbox.values()] for (y,x),inbox in zip(self.positions,self.inboxes)]

    def global_observation(self):
        board = np.stack([self.board == t for t in range(5)]+[np.zeros_like(self.board)]*4).astype(np.float32)
        for channel,positions in ((5,self.artifacts),(6,self.plates),
                                  (7,[p for i,p in enumerate(self.positions) if self.active(i)])):
            for y,x in positions:
                board[channel,y,x] += 1
        board[8].fill(self.open)
        for patrol in self.patrols:
            board[8][patrol.position] = -1
        choices = self.choices()
        features = np.zeros((1+self.rules.candidates,ADMIN_FEATURES),np.float32)
        features[:,4:] = (self.tick/self.rules.horizon, self.budget/max(1,self.rules.budget),
                          self.solved, len(self.artifacts)/2, sum(self.escaped)/self.rules.runners, 1)
        for i,pair in enumerate(choices[1:],1):
            features[i,:4] = np.asarray(pair).flatten()/(self.rules.size-1)
            features[i,9] = 0
        return board,features,np.arange(len(features))<len(choices)

    def snapshot(self):
        state = dict(tick=self.tick, positions=self.positions.copy(), artifacts=sorted(self.artifacts),
                    solved=self.solved, open=self.open, escaped=self.escaped.copy(), budget=self.budget,
                    messages=self.messages.tolist(), signals=self.signals.tolist())
        if self.rules.patrols or self.rules.night_patrols:
            state.update(patrols=[p.position for p in self.patrols],
                         stagger=[max(0, end-self.tick) for end in self.stagger_until])
        if self.rules.night_ticks:
            state["night"] = self.night
        if self.rules.runner_health:
            state.update(health=self.health.copy(),
                         eliminated=[self.eliminated(i) for i in range(self.rules.runners)])
        if self.rules.radio_memory:
            state["inboxes"] = [[report.replay() for _,report in sorted(inbox.items())] for inbox in self.inboxes]
        return state
