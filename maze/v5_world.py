"""Versioned population, physical abilities, and three independent faction outcomes."""
from dataclasses import dataclass

import numpy as np

from .v4_agents import translate
from .v4_layout import floor, neighbors
from .v4_world import Rules4, World4, manhattan
from .v5_social import Dialogue
from .world import MOVES

PROFILES = ("sprinter","scout","guardian","climber","sentinel")
ABILITIES = ("none","hold","climb","offer","accept","drop")
CHARACTERS = ("Mica","Fen","Ember","Nettle","Sable")
COLORS = ("#e2bb67","#89c6c0","#e79780","#b8a3dd","#b8c58a")


@dataclass(frozen=True)
class Rules5(Rules4):
    size: int = 17
    mode: str = "specialized"
    population: int = 5
    capabilities: bool = True
    disabled: str = ""
    communication: bool = True
    intents: bool = True
    speech_range: int = 3
    speech_cooldown: int = 3
    delivery_delay: int = 1
    custody: int = 44
    reclaim: int = 18
    sensor_range: int = 5
    sensor_interval: int = 5
    sensor_true: float = .70
    sensor_false: float = .12
    quorum: int = 2
    climb_once_per_phase: bool = True

    def __post_init__(self):
        super().__post_init__()
        if (self.mode not in ("classic","specialized","hidden") or self.population not in (4,5)
            or (self.mode=="classic" and self.population!=4) or (self.mode=="hidden" and self.population!=5)
            or self.disabled not in ("",*PROFILES)
            or not 1<=self.speech_range<=6 or not 1<=self.delivery_delay<=5 or self.speech_cooldown<1
            or self.custody<4 or self.reclaim<2 or not 2<=self.quorum<=4
            or not 1<=self.sensor_range<=10 or not 2<=self.sensor_interval<=15
            or not 0<=self.sensor_true<=1 or not 0<=self.sensor_false<=1):
            raise ValueError("Invalid V5 population or dialogue rules")


@dataclass(frozen=True)
class Action:
    move: int = 0
    tool: int = 0
    speak: int = 0
    vote: int = -1
    aim: tuple | None = None
    boost: int = 0


class World5(World4):
    def __init__(self,rules,seed):
        super().__init__(rules,seed)
        n = rules.population
        self.saboteur = int(np.random.default_rng([seed,8830]).integers(n)) if rules.mode=="hidden" else None
        self.loyal = tuple(i for i in range(n) if i!=self.saboteur)
        profiles = list(PROFILES[:n]) if rules.mode!="classic" and rules.capabilities else ["ordinary"]*n
        np.random.default_rng([seed,358]).shuffle(profiles)
        self.capabilities = [p if p!=rules.disabled else "ordinary" for p in profiles]
        self.max_health = [rules.health+int(p=="guardian") for p in self.capabilities]
        self.health = self.max_health.copy()
        self.dialogue = Dialogue(n)
        self.intentions = [None]*n
        self.known = [set() for _ in range(n)]
        self.met = [set() for _ in range(n)]
        self.visited = [{p} for p in self.positions]
        self.distance = [0]*n
        self.outside = [0]*n
        self.cooldowns = [0]*n
        self.climbing = [None]*n
        self.last_climb_phase = [None]*n
        self.holds = {}
        self.warning = [False]*n
        self.warnings = [None]*n
        self.exposed = False
        self.previous_custodian = None
        self.release = self.custody_start = -100
        self.key_offer = None
        self.climbs = self.make_climbs()
        # Designated route endpoints and the wall itself are permanent under edits.
        self.protected.update(p for edge in self.climbs for p in edge)
        self.local = self.scan()
        self.initial = self.snapshot()

    def start_positions(self):
        points = super().start_positions()
        if self.rules.population==5:
            points.append((self.rules.size//2,)*2)
        np.random.default_rng([self.seed,451]).shuffle(points)
        return points

    def make_climbs(self):
        options = []
        excluded = set(self.layout.slots)|self.protected
        for y,x in np.argwhere((self.layout.zones<255)&(self.layout.zones>0)&(self.board==0)):
            wall = (int(y),int(x))
            if wall in excluded:
                continue
            for dy,dx in ((1,0),(0,1)):
                a,b = (wall[0]-dy,wall[1]-dx),(wall[0]+dy,wall[1]+dx)
                if all(floor(self.board,p) and not self.home(p) and p not in excluded for p in (a,b)):
                    options.append((a,wall,b))
        rng = np.random.default_rng([self.seed,510])
        return tuple(options[j] for j in rng.permutation(len(options))[:16])

    def creature_free(self,beast):
        return self.tick>=self.holds.get(beast.id,-1)

    @property
    def climb_phase(self):
        return self.tick//self.rules.ticks, self.night

    def climb_available(self,i):
        return self.capabilities[i]=="climber" and (
            not self.rules.climb_once_per_phase or self.last_climb_phase[i]!=self.climb_phase)

    def edit(self,pair,legal):
        super().edit(pair,legal)
        if pair is not None:
            self.local = self.scan()

    def view(self,i):
        sight = 9 if self.capabilities[i]=="scout" else 6
        radius = 4 if self.capabilities[i]=="scout" else 3
        view = super().view(i,radius,sight)
        here = view["anchor"]
        relative = lambda p:(p[0]-here[0],p[1]-here[1])
        view.update(scheduled=self.rules.gates, capability=self.capabilities[i], max_health=self.max_health[i],
                    population=self.rules.population, warning=self.warning[i],
                    cooldown=max(0,self.cooldowns[i]-self.tick), climbing=self.climbing[i] is not None,
                    climb_available=self.climb_available(i),
                    sprint=self.capabilities[i]=="sprinter" and self.tick%3==2,
                    reports=self.dialogue.navigation_reports(i,here),social=self.dialogue.incoming(i,here),
                    climbs=[(relative(a),relative(b)) for a,_,b in self.climbs if here in (a,b) or (
                        relative(a) in view["tiles"] and relative(b) in view["tiles"] and
                        (self.vision(here,a,sight) or self.vision(here,b,sight)))])
        return view

    def scan(self):
        views = []
        for i,p in enumerate(self.positions):
            view = self.view(i) if self.active(i) else None
            views.append(view)
            if view is None:
                continue
            self.met[i].update(j for j,_,_ in view["team"])
            self.met[i].update(e["runner"] for e in view["social"])
            for delta,(wall,kind) in view["tiles"].items():
                if not wall:
                    self.known[i].add(translate(p,delta))
                if kind in ("key","exit"):
                    cell = translate(p,delta)
                    msg = "KEY_FOUND" if kind=="key" else "EXIT_FOUND"
                    self.dialogue.notice(i,msg,cell,self.tick)
                    self.discover(i,kind,cell)
            if view["threats"]:
                self.dialogue.notice(i,"THREAT_REPORT",translate(p,view["threats"][0]),self.tick)
            if view["held"] and not view["unlocked"]:
                self.dialogue.notice(i,"KEY_ACQUIRED",p,self.tick)
        return views

    def discover(self,i,kind,cell):
        if kind not in self.discovered[i]:
            self.discovered[i].add(kind)
            self.event(kind+"_discovered",runner=i,cell=cell)

    @property
    def hearing(self):
        return self.rules.population==5 and (self.tick>0 and self.phase==0 or self.tick==self.rules.horizon-1)

    def tools(self,i):
        options = [("none",None)]
        if not self.active(i) or self.climbing[i] is not None:
            return options
        p = self.positions[i]
        cap = self.capabilities[i]
        if cap=="guardian" and self.tick>=self.cooldowns[i] and not self.stagger[i]:
            options.extend(("hold",b.id) for b in self.creatures if self.creature_free(b)
                           and manhattan(p,b.pos)<=1 and self.vision(p,b.pos,1))
        if self.climb_available(i) and not self.stagger[i]:
            options.extend(("climb",b if p==a else a) for a,_,b in self.climbs if p in (a,b))
        near = [j for j,q in enumerate(self.positions) if j!=i and self.active(j)
                and manhattan(p,q)<=1 and self.vision(p,q,1)]
        return options+self.key_tools(i,near)

    def key_tools(self,i,near):
        options = []
        if self.carrier==i and not self.opened:
            options.append(("drop",None))
            options.extend(("offer",j) for j in near if not self.barred(j))
        if self.key_offer and self.key_offer[1]==i and self.key_offer[0] in near and (
                self.carrier==self.key_offer[0] and self.tick-self.key_offer[2]<=4 and not self.barred(i)):
            options.append(("accept",self.key_offer[0]))
        return options

    def barred(self,i):
        return i==self.previous_custodian and self.tick<self.release

    def drop(self,i,cause):
        if self.carrier!=i or self.opened:
            return
        self.carrier,self.key = None,self.positions[i]
        self.key_offer = None
        self.previous_custodian,self.release = i,self.tick+self.rules.reclaim
        self.event("key_drop",runner=i,cell=self.key,cause=cause)

    def contact(self,i,beast):
        super().contact(i,beast)
        if not self.active(i) and self.climbing[i]:
            self.climbing[i] = None

    def interact(self,pickup=True):
        for i,p in enumerate(self.positions):
            if self.active(i) and pickup and p==self.key and not self.barred(i):
                self.key,self.carrier = None,i
                self.custody_start = self.tick
                self.event("key_acquired",runner=i,cell=p)
        if self.carrier is not None and self.active(self.carrier) and not self.opened and (
                self.positions[self.carrier]==self.layout.exit):
            self.opened = True
            self.event("exit_unlocked",runner=self.carrier,cell=self.layout.exit)
            self.dialogue.notice(self.carrier,"EXIT_UNLOCKED",self.layout.exit,self.tick)
        if self.opened:
            for i,p in enumerate(self.positions):
                if self.active(i) and p==self.layout.exit:
                    self.escaped[i] = True
                    self.event("escape",runner=i,cell=p)

    def ballot(self,actions):
        if not self.hearing:
            return
        correct = 0
        for i,action in enumerate(actions):
            vote = action.vote
            if not self.active(i):
                continue
            if vote!=-1 and (vote==i or vote not in self.met[i]):
                raise ValueError("Ballot names an unseen inhabitant")
            self.event("ballot",runner=i,target=vote)
            correct += i!=self.saboteur and vote==self.saboteur
        if correct>=self.rules.quorum and not self.exposed:
            self.exposed = True
            self.event("exposure")

    def act(self,i,tool):
        kind,target = tool
        p = self.positions[i]
        if kind=="hold":
            self.holds[target] = self.tick+4
            self.cooldowns[i] = self.tick+10
            q = next(b.pos for b in self.creatures if b.id==target)
            self.event("hold",runner=i,creature=target,cell=q,duration=3)
        elif kind=="climb":
            self.last_climb_phase[i] = self.climb_phase
            self.climbing[i] = (p,target,self.tick+3)
            self.event("climb",runner=i,cell=p,landing=target,end=self.tick+3)
        elif kind=="drop":
            self.drop(i,"voluntary")
        elif kind=="offer":
            self.key_offer = i,target,self.tick
            self.event("key_offer",runner=i,receiver=target,cell=p)
        elif kind=="accept" and self.carrier==target:
            self.carrier,self.key_offer = i,None
            self.previous_custodian,self.release = target,self.tick+self.rules.reclaim
            self.event("key_transfer",runner=target,receiver=i,cell=p)

    def locomotion(self,i,move):
        p = self.positions[i]
        q = translate(p,MOVES[move])
        if p!=q and self.edge(p,q):
            self.positions[i] = q
            self.distance[i] += 1
            self.visited[i].add(q)
            return True
        return False

    def step5(self,actions):
        if self.done or len(actions)!=len(self.positions):
            raise ValueError("Invalid population action batch")
        available = []
        speech = []
        for i,a in enumerate(actions):
            tools = self.tools(i)
            utterances = self.dialogue.offers(self,i)
            if not (0<=a.move<len(MOVES) and 0<=a.boost<len(MOVES)
                    and 0<=a.tool<len(tools) and 0<=a.speak<len(utterances)):
                raise ValueError("Illegal action index")
            if a.aim is not None and a.aim not in self.known[i]:
                raise ValueError("Intention refers to an unobserved location")
            available.append(tools[a.tool])
            speech.append(utterances[a.speak])
        self.ballot(actions)
        for i,a in enumerate(actions):
            if self.active(i):
                self.dialogue.send(self,i,speech[i])
                self.intentions[i] = a.aim
        old_night = self.night
        moved = set()
        for i,(a,tool) in enumerate(zip(actions,available)):
            if not self.active(i):
                continue
            if self.climbing[i]:
                continue
            self.act(i,tool)
            kind = tool[0]
            if self.stagger[i]:
                self.stagger[i] -= 1
                if self.stagger[i]%2==0:
                    continue
            if self.stationary_tool(kind):
                continue
            if self.locomotion(i,a.move):
                moved.add(i)
        # Every first substep resolves before any second substep.
        for i in range(len(actions)):
            if self.active(i):
                self.touch(i)
        self.interact()
        for i,(a,tool) in enumerate(zip(actions,available)):
            if (i in moved and self.active(i) and self.capabilities[i]=="sprinter" and self.tick%3==2
                and self.climbing[i] is None and not self.stagger[i] and self.locomotion(i,a.boost)):
                self.event("sprint",runner=i,cell=self.positions[i])
                self.touch(i)
                self.interact()
        self.tick += 1
        for i,climb in enumerate(self.climbing):
            if climb and climb[2]<=self.tick and self.active(i):
                self.positions[i] = climb[1]
                self.distance[i] += 2
                self.visited[i].add(climb[1])
                self.climbing[i] = None
                self.event("climb_landed",runner=i,cell=climb[1])
                self.touch(i)
                self.interact()
        self.expire_custody()
        self.interact(pickup=False)
        self.phase_transition(old_night)
        self.advance_needs()
        self.hunt()
        self.sensor()
        self.dialogue.deliver(self)
        self.local = self.scan()
        for i,p in enumerate(self.positions):
            self.outside[i] += int(self.active(i) and not self.home(p))
        self.finish_round(actions)

    def stationary_tool(self,kind):
        return kind in ("hold","climb")

    def expire_custody(self):
        if self.carrier is not None and not self.opened and self.tick-self.custody_start>=self.rules.custody:
            self.drop(self.carrier,"custody expired")

    def advance_needs(self):
        pass

    def finish_round(self,actions):
        if all(self.escaped[i] for i in self.loyal):
            self.event("team_escape",cell=self.layout.exit)
            self.done = True
        elif self.tick>=self.rules.horizon or not any(self.active(i) for i in self.loyal):
            self.event("timeout" if self.tick>=self.rules.horizon else "team_defeat")
            self.done = True

    def touch(self,i):
        for beast in self.creatures:
            if self.creature_free(beast):
                self.contact(i,beast)

    def phase_transition(self,old_night):
        if old_night==self.night:
            return
        self.event("sunset" if self.night else "dawn")
        if self.night:
            outside = [i for i,p in enumerate(self.positions) if self.active(i) and not self.home(p)]
            self.event("gates_closed" if self.rules.gates else "night",outside=outside)
            self.spawn(self.rules.night_creatures,True)
            return
        nocturnal = {b.id for b in self.creatures if b.nocturnal}
        self.creatures = [b for b in self.creatures if not b.nocturnal]
        self.holds = {i:t for i,t in self.holds.items() if i not in nocturnal}
        if self.rules.gates:
            self.event("gates_open")
        if self.rules.food:
            box = self.tick//self.rules.ticks%2==0
            available = min(12,self.food+2+3*box)
            demand = sum(self.active(i) for i in range(len(self.positions)))
            self.food,self.hungry = max(0,available-demand),available<demand
            self.event("supply",food=self.food,box=box,shortage=self.hungry)
        self.dawn_recovery()

    def dawn_recovery(self):
        for i,p in enumerate(self.positions):
            if self.active(i) and self.home(p) and not self.hungry:
                self.health[i] = self.max_health[i]

    def sensor(self):
        if self.tick%self.rules.sensor_interval:
            return
        for i,p in enumerate(self.positions):
            if self.capabilities[i]!="sentinel" or not self.active(i):
                continue
            threat = any(manhattan(p,b.pos)<=self.rules.sensor_range for b in self.creatures)
            chance = self.rules.sensor_true if threat else self.rules.sensor_false
            rng = np.random.default_rng([self.seed,819,i,self.tick])
            self.warning[i] = rng.random()<chance
            self.warnings[i] = (self.tick,self.warning[i],threat)
            if self.warning[i]:
                self.event("warning",runner=i,cell=p)
                self.dialogue.notice(i,"DANGER_SUSPECTED",p,self.tick)

    def snapshot(self):
        state = super().snapshot()
        if hasattr(self,"climbing"):
            state.update(cooldowns=[max(0,t-self.tick) for t in self.cooldowns],
                         climbing=self.climbing.copy(),warning=self.warning.copy(),
                         held={b.id:self.holds[b.id]-self.tick for b in self.creatures if not self.creature_free(b)})
            if self.rules.climb_once_per_phase:
                state["climbs_left"] = [int(self.climb_available(i)) for i in range(len(self.positions))]
        return state

    def results(self):
        alive = sum(h>0 for h in self.health)
        escapes = sum(self.escaped)
        loyal_escaped = sum(self.escaped[i] for i in self.loyal)
        loyal_won = loyal_escaped==len(self.loyal)
        hidden = self.saboteur is not None
        joint = hidden and alive==self.rules.population and escapes==0 and not self.exposed
        cost = (self.rules.budget-self.budget)*self.rules.edit_cost
        votes = [e for e in self.events if e["kind"]=="ballot" and e["target"]!=-1 and e["runner"] in self.loyal]
        correct = sum(e["target"]==self.saboteur for e in votes)
        return dict(ticks=self.tick,success=loyal_won,survived=alive,escaped=escapes,
                    loyal_escaped=loyal_escaped,loyal_survived=sum(self.health[i]>0 for i in self.loyal),
                    all_escaped=all(self.escaped),administrator_win=not loyal_won,
                    admin_return=(1 if not loyal_won else -1)-cost,edit_cost=cost,
                    saboteur_win=joint,all_alive=alive==self.rules.population,no_escape=escapes==0,
                    non_exposure=not self.exposed,exposed=self.exposed,
                    correct_votes=correct,false_votes=len(votes)-correct,
                    key_delivery=self.opened,key_discovered=sum("key" in d for d in self.discovered),
                    exit_discovered=sum("exit" in d for d in self.discovered),distance=sum(self.distance),
                    outside=sum(self.outside),coverage=len(set.union(*self.visited))/int(self.board.sum()))

    def saboteur_reward(self):
        scores = self.results()
        deaths = self.rules.population-scores["survived"]
        if deaths:
            return -2-deaths/self.rules.population
        if scores["saboteur_win"]:
            return 1.
        return -.65*int(not scores["no_escape"])-.35*int(not scores["non_exposure"])
