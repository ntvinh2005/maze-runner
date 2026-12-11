"""Large expeditions, physical energy accounting and local observation evidence."""
from collections import Counter, deque
from dataclasses import asdict, dataclass, replace

from .v4_world import Report, manhattan
from .v57_tasks import LIFETIME
from .v581_world import Dialogue581, KeyDialogue581, KeyWorld581, Rules581, World581, setup581

CALENDAR = {13:(56,24,4,44), 17:(64,27,4,44), 25:(91,27,4,64),
            31:(120,35,5,96), 41:(160,45,6,140), 51:(200,60,6,180)}
ECONOMY = "activity-based"
CAUSES = ("passive","walking","sprinting","farm","climb","hold","rest","sleep")


@dataclass(frozen=True)
class Rules59(Rules581):
    discovery_log: bool = False
    shared_board: bool = False
    death_penalty: float = -2.
    unlock_reward: float = .5
    time_penalty: float = .4
    allowed_sizes = tuple(CALENDAR)
    allowed_economies = (*Rules581.allowed_economies, ECONOMY)
    max_cycle = 260

    def __post_init__(self):
        super().__post_init__()
        if self.death_penalty > 0 or self.unlock_reward < 0 or self.time_penalty < 0:
            raise ValueError("Invalid expedition reward coefficients")


def setup59(preset="farming", size=31, *, economy=ECONOMY, budget=6, dynamic=True,
            mode="specialized", population=None, **changes):
    if size not in CALENDAR or economy not in Rules59.allowed_economies:
        raise ValueError("Unknown expedition size or economy")
    options = dict(mode=mode, budget=budget, dynamic=dynamic,
                   access_keys=2 if mode=="hidden" else 1)
    if population is not None:
        options["population"] = population
    base_size = min(size,31)
    values = asdict(setup581(preset, base_size, **options))
    day, night, days, custody = CALENDAR[size]
    values.update(size=size, daylight=day, ticks=day+night, days=days, custody=custody, economy=economy)
    if economy == ECONOMY:
        values.update(awake_energy=.06, movement_energy=.40)
    elif economy == "legacy":
        from .v52_match import setup
        old = setup(base_size,preset,mode,population,economy="legacy")
        for name in ("initial_satiety","initial_energy","awake_energy","movement_energy","awake_hunger",
                     "sleep_hunger","movement_hunger","farming_energy","climbing_energy","holding_energy",
                     "normalize_passive","recovery_actions"):
            values[name] = getattr(old,name)
    values.update(changes)
    return Rules59(**values)


class ExpeditionDialogue:
    def send(self,w,i,p):
        super().send(w,i,p)
        if p.kind == "TASK_PROPOSAL":
            packet = self.queue[-1][1]
            task = self.tasks[i][packet["id"]]
            # A lower bound from the speaker's known target. Longer disconnected
            # routes remain uncertain, so allow a bounded fallback margin.
            distance = manhattan(w.positions[i],task.target)
            if task.target in w.known[i]:
                from .v4_layout import neighbors
                seen = {w.positions[i]:0}
                frontier = deque(seen)
                while frontier and task.target not in seen:
                    cell = frontier.popleft()
                    for nxt in neighbors(cell):
                        if nxt in w.known[i] and nxt not in seen:
                            seen[nxt] = seen[cell]+1
                            frontier.append(nxt)
                distance = seen.get(task.target, distance*2)
            duration = min(w.rules.ticks,max(LIFETIME, distance*2+16))
            expires = min(w.rules.horizon,w.tick+duration)
            self.tasks[i][task.id] = replace(task,expires=expires)
            packet["deadline"] = expires
            w.events[-1]["deadline"] = expires

    def deliver(self,w):
        super().deliver(w)
        for i,arrivals in enumerate(self.arrivals):
            for event in arrivals:
                if "deadline" in event and event.get("task_id") in self.tasks[i]:
                    key = event["task_id"]
                    self.tasks[i][key] = replace(self.tasks[i][key],expires=event["deadline"])


class Dialogue59(ExpeditionDialogue, Dialogue581):
    pass


class KeyDialogue59(ExpeditionDialogue, KeyDialogue581):
    pass


class SocialEvidence:
    """Bounded per-observer evidence with explicit freshness and source."""
    def __init__(self,observer):
        self.observer = observer
        self.contacts = {}
        self.history = deque(maxlen=64)
        self.roots = deque(maxlen=128)
        self.counts = {}

    def ingest(self,world,view,arrivals):
        stamp, origin = view["tick"],view["anchor"]
        touched, rows = {}, []
        for peer,offset,held in view["team"]:
            cell = tuple(a+b for a,b in zip(origin,offset))
            observation = dict(subject=peer,capability=world.capabilities[peer],cell=cell,key=held,
                               health=world.health[peer],activity=world.activity[peer],tick=stamp,
                               source=self.observer,provenance="direct")
            self.contacts[peer] = observation
            touched[peer] = observation
        for note in arrivals:
            root = note.get("root") or note["id"]
            if root in self.roots:
                continue
            self.roots.append(root)
            peer = note.get("origin",note["runner"])
            record = {k:note[k] for k in ("type","cell","sent","observed","task_id","task") if k in note}
            record.update(observer=self.observer,subject=peer,source=note["runner"],
                          root=root,tick=stamp,provenance="report")
            self.history.append(record)
            rows.append(record)
            counts = self.counts.setdefault(peer,Counter())
            counts[note["type"]] += 1
        return list(touched.values()),rows

    def observe_events(self,world,events,visible):
        rows=[]
        for event in events:
            if event["kind"] not in ("give_food","key_transfer","hold","task_complete","escort_step"):
                continue
            peer=event.get("runner")
            other=event.get("receiver",event.get("peer",event.get("carrier")))
            if self.observer not in (peer,other) and peer not in visible:
                continue
            cell=event.get("cell")
            if self.observer not in (peer,other) and (cell is None or cell not in visible.values()):
                continue
            if other is not None and other!=self.observer and other not in visible and peer!=self.observer:
                other=None
            record=dict(observer=self.observer,subject=peer,partner=other,type=event["kind"],cell=cell,
                        tick=event["tick"],source=self.observer,provenance="direct")
            self.history.append(record)
            rows.append(record)
            self.counts.setdefault(peer,Counter())[event["kind"]]+=1
        return rows

    def rows(self,tick,position,population):
        """No identity index or hidden allegiance is included in learned features."""
        for j in range(population):
            if j == self.observer:
                continue
            item = self.contacts.get(j)
            counts = self.counts.get(j,Counter())
            caps = ("ordinary","sprinter","scout","guardian","climber","sentinel")
            yield j, [float(item is not None), *[float(bool(item) and item["capability"]==c) for c in caps],
                      min(1.,(tick-item["tick"])/100) if item else 1.,
                      min(1.,manhattan(position,item["cell"])/40) if item else 1.,
                      item["health"]/3 if item else 0.,float(bool(item) and item["key"]),
                      *[min(1.,counts[t]/8) for t in ("FOOD_REQUEST","TASK_ACCEPT","TASK_REJECT",
                                                      "give_food","key_transfer","hold")]]


class ExpeditionWorld:
    def __init__(self,rules,seed):
        self.energy_ledger = []
        self.walks = []
        self._step_open = False
        self._event_start = 0
        self.social = [SocialEvidence(i) for i in range(rules.population)]
        self.evidence = None
        self._known_map = [{} for _ in range(rules.population)]
        self.board_notes = {}
        self.board_reads = [{} for _ in range(rules.population)]
        super().__init__(rules,seed)
        if rules.team_tasks:
            old = self.dialogue
            self.dialogue = (KeyDialogue59 if rules.access_keys==2 else Dialogue59)(rules.population)
            self.dialogue.facts = old.facts
            self.local = self.scan()
        self.capture()

    @property
    def board_cell(self):
        return (self.rules.size//2,)*2

    def readable_board(self,i):
        return [(key,seen) for key,seen in self.board_notes.items()
                if key[0]!=i and key not in self.board_reads[i] and
                (key[1] not in ("THREAT_REPORT","ROUTE_BLOCKED") or self.tick-seen<=10)]

    def tools(self,i):
        tools=super().tools(i)
        if not (self.rules.shared_board and self.active(i) and self.positions[i]==self.board_cell):
            return tools
        if self.activity[i]!="awake" or self.climbing[i]:
            return tools
        for kind in ("KEY_FOUND","EXIT_FOUND","EXIT_UNLOCKED","THREAT_REPORT","ROUTE_BLOCKED"):
            evidence=self.dialogue.facts[i].get(kind)
            if evidence is not None:
                point,stamp=evidence
                key=(i,kind,point)
                if key not in self.board_notes and (kind!="THREAT_REPORT" or self.tick-stamp<=6):
                    tools.append(("board_write",kind))
        if self.readable_board(i):
            tools.append(("board_read",None))
        return tools

    def stationary_tool(self,kind):
        return kind in ("board_read","board_write") or super().stationary_tool(kind)

    def act(self,i,tool):
        kind,target=tool
        if kind=="board_write":
            cell,seen=self.dialogue.facts[i][target]
            key=(i,target,cell)
            self.board_notes[key]=seen
            self.event("board_publish",runner=i,cell=self.board_cell,report=target,reported_at=cell,observed=seen)
            while len(self.board_notes)>24:
                del self.board_notes[next(iter(self.board_notes))]
        elif kind=="board_read":
            records=[]
            for key,seen in self.readable_board(i):
                src,topic,cell=key
                self.board_reads[i][key]=seen
                records.append(dict(source=src,type=topic,cell=cell,observed=seen,tick=self.tick))
            self.event("board_read",runner=i,cell=self.board_cell,records=records)
            while len(self.board_reads[i])>48:
                del self.board_reads[i][next(iter(self.board_reads[i]))]
        else:
            super().act(i,tool)

    def view(self,i):
        v=super().view(i)
        if self.rules.shared_board:
            v["unscored_tools"]=("board_read","board_write")
            types={"KEY_FOUND":"key","EXIT_FOUND":"exit","EXIT_UNLOCKED":"exit","THREAT_REPORT":"threat"}
            for (src,kind,cell),seen in self.board_reads[i].items():
                if kind in types and (kind!="THREAT_REPORT" or self.tick-seen<=10):
                    offset=tuple(a-b for a,b in zip(cell,v["anchor"]))
                    v["reports"].append(Report(src,types[kind],offset,seen))
        return v

    def locomotion(self,i,move):
        if not super().locomotion(i,move):
            return False
        sprint = bool(self.walks[i])
        self.walks[i].append(self.positions[i])
        if self.rules.needs and self.rules.economy==ECONOMY:
            self.change_energy(i,-self.rules.movement_energy,"sprinting" if sprint else "walking")
        return True

    def awake_cost(self,i,steps):
        passive=-self.rules.awake_energy*self.rules.passive_scale
        if self.rules.economy == ECONOMY:
            self.change_energy(i,passive,"passive")
            return
        self.change_energy(i,passive,"passive")
        walk = len(self.walks[i])
        if walk:
            self.change_energy(i,-self.rules.movement_energy,"walking")
        if walk==2:
            self.change_energy(i,-self.rules.movement_energy,"sprinting")
        if steps>walk:
            self.change_energy(i,-self.rules.movement_energy*(steps-walk),"climb")

    def change_energy(self,i,amount,cause):
        begin = self.energy[i]
        super().change_energy(i,amount,cause)
        if self._step_open and amount:
            self.energy_ledger[i].append([cause,round(amount,8),round(self.energy[i]-begin,8)])

    def step5(self,actions):
        self.energy_ledger = [[] for _ in self.positions]
        self.walks = [[] for _ in self.positions]
        self._event_start = len(self.events)
        self._step_open = True
        super().step5(actions)
        self._step_open = False
        self.capture()

    def capture(self):
        evidence=[]
        for i,view in enumerate(self.local):
            if view is None:
                evidence.append(None)
                continue
            origin=view["anchor"]
            position=lambda delta:tuple(a+b for a,b in zip(origin,delta))
            arrivals=getattr(self.dialogue,"arrivals",None)
            contacts, notes=self.social[i].ingest(self,view,arrivals[i] if arrivals is not None else ())
            for event in self.events[self._event_start:]:
                if event["kind"]=="board_read" and event["runner"]==i:
                    for item in event["records"]:
                        entry=dict(item,observer=i,subject=item["source"],provenance="board")
                        self.social[i].history.append(entry)
                        notes.append(entry)
            notes += self.social[i].observe_events(self,self.events[self._event_start:],
                      {j:position(delta) for j,delta,_ in view["team"]})
            if not self.rules.discovery_log:
                continue
            changes=[]
            for delta,(wall,kind) in view["tiles"].items():
                p=position(delta)
                code="wall" if wall else kind or "floor"
                if self._known_map[i].get(p)!=code:
                    changes.append([*p,code,int(p not in self._known_map[i])])
                    self._known_map[i][p]=code
            evidence.append(dict(tiles=changes, contacts=contacts, notes=notes,
                                 threats=[position(d) for d in view["threats"]]))
        self.evidence=evidence if self.rules.discovery_log else None


class World59(ExpeditionWorld,World581):
    pass


class KeyWorld59(ExpeditionWorld,KeyWorld581):
    pass


def make_world(rules,seed):
    return (KeyWorld59 if rules.access_keys==2 else World59)(rules,seed)


def loyal_reward(world,before):
    """Reward a transition once. No survival or resource shaping."""
    old_health,old_escape,old_open=before
    escaped=sum(world.escaped[i] and not old_escape[i] for i in world.loyal)
    deaths=sum(world.health[i]<=0<old_health[i] for i in world.loyal)
    full=bool(escaped and all(world.escaped[i] for i in world.loyal))
    parts=dict(escape=2.*escaped,death=world.rules.death_penalty*deaths,
               unlock=world.rules.unlock_reward*bool(world.opened and not old_open),
               team=10.*full,time=-world.rules.time_penalty/world.rules.horizon)
    return sum(parts.values()),parts


def reward_snapshot(world):
    return world.health.copy(),world.escaped.copy(),world.opened
