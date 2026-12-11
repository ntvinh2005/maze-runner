"""Time-dependent routes through remembered floor and gates."""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count

from .v4_agents import translate
from .world import MOVES


@dataclass(frozen=True)
class Schedule:
    cycle: int
    daylight: int
    chase_night: int = 1
    night_sensing: int = 6
    day_sensing: int = 5
    predator: str = "classic"
    day_creatures: int = 1
    size: int = 17
    horizon: int = 364
    energy_tick: float = .4
    hunger_tick: float = .28
    energy_step: float = .2
    hunger_step: float = .1
    climb_energy: float = 4.
    meal: float = 47.
    climb_walking_charge: bool = True

    @classmethod
    def from_rules(cls,rules):
        return cls(rules.ticks,rules.daylight,rules.night_chase,rules.night_sensing,rules.sensing,rules.predator,
                   rules.day_creatures,rules.size,rules.horizon,rules.awake_energy*rules.passive_scale,
                   rules.awake_hunger*rules.passive_scale,rules.movement_energy,rules.movement_hunger,
                   rules.climbing_energy,rules.meal,rules.economy!="activity-based")

    def night(self,tick):
        return tick%self.cycle>=self.daylight

    def phase(self,tick):
        return 2*(tick//self.cycle)+self.night(tick)

    def next_phase(self,tick):
        return tick+(self.cycle if self.night(tick) else self.daylight)-tick%self.cycle

    def dawn(self,tick):
        return tick+self.cycle-tick%self.cycle


@dataclass(frozen=True)
class Plan:
    arrival: int
    route: tuple
    first: tuple
    risk: float
    stale: float
    steps: int
    climbs: int
    spent_phase: int = -1

    def score(self,start):
        return self.arrival-start+4.2*self.risk+.35*self.stale


def direction(a,b):
    return MOVES.index((b[0]-a[0],b[1]-a[1]))


class TimedNavigation:
    def __init__(self,mind,v,schedule,risk):
        self.mind=mind
        self.schedule=schedule
        self.risk=risk
        self.tick=v["tick"]
        self.stagger=v["stagger"]
        self.hunger_stride=v.get("hunger_stride",1)
        self.scheduled=v["scheduled"]
        self.sprinter=v["capability"]=="sprinter" and not v.get("severe_hunger")
        self.climber=v["capability"]=="climber"
        self.waking=bool(v["needs"] and v["needs"]["activity"]!="awake")
        self.limit=self.tick+v["remaining"]
        self.shortcuts={}
        if self.climber:
            for edge in mind.shortcuts:
                a,b=sorted(edge)
                if self.floor(a) and self.floor(b) and self.home(a)==self.home(b):
                    self.shortcuts.setdefault(a,[]).append(b)
                    self.shortcuts.setdefault(b,[]).append(a)
        self.already_climbed=self.schedule.phase(self.tick) if self.climber and not v["climb_available"] else -1

    def floor(self,p):
        return p in self.mind.cells and not self.mind.cells[p].wall

    def home(self,p):
        return p in self.mind.cells and self.mind.cells[p].feature=="glade"

    def geometric_edge(self,p,q):
        return self.floor(q) and (self.home(p)==self.home(q) or frozenset((p,q)) in self.mind.gates)

    def edge(self,p,q,tick,creature=False):
        return (self.geometric_edge(p,q) and (not creature or not self.home(q)) and
                not (self.scheduled and self.schedule.night(tick) and self.home(p)!=self.home(q)))

    def walk_tick(self,tick):
        # V5 decrements stagger before locomotion; prior values 3 and 1 skip a move.
        tick=max(tick,self.tick+int(self.waking))
        while tick%self.hunger_stride or (self.stagger>tick-self.tick and (self.stagger-(tick-self.tick)-1)%2==0):
            tick+=1
        return tick

    def walk(self,p,tick):
        tick=self.walk_tick(tick)
        for delta in MOVES[1:]:
            q=translate(p,delta)
            if not self.geometric_edge(p,q):
                continue
            t=tick
            if not self.edge(p,q,t):
                t=self.walk_tick(self.schedule.dawn(t))
            yield t,(q,),False
            if self.sprinter and t%3==2 and self.stagger<=t-self.tick:
                for next_delta in MOVES[1:]:
                    r=translate(q,next_delta)
                    if r!=p and self.edge(q,r,t):
                        yield t,(q,r),False

    def links(self,p,plan):
        yield from self.walk(p,plan.arrival)
        for q in sorted(self.shortcuts.get(p,())):
            t=max(plan.arrival,self.tick+int(self.waking),self.tick+self.stagger)
            if self.schedule.phase(t)==plan.spent_phase:
                t=self.schedule.next_phase(t)
            yield t,(q,),True

    def routes(self,start):
        initial=Plan(self.tick,(),(),0.,0.,0,0,self.already_climbed)
        serial=count()
        labels={}
        queued={}
        routes={}
        queue=[(self.tick,0.,next(serial),start,initial)]
        while queue:
            _,_,_,p,plan=heappop(queue)
            state=p,(plan.spent_phase if self.schedule.phase(plan.arrival)==plan.spent_phase else -1)
            if state in labels:
                continue
            labels[state]=plan
            routes.setdefault(p,plan)
            for depart,cells,climb in self.links(p,plan):
                arrival=depart+(3 if climb else 1)
                if arrival>self.limit:
                    continue
                used=self.schedule.phase(depart) if climb else plan.spent_phase
                dst=cells[-1]
                k=dst,(used if used==self.schedule.phase(arrival) else -1)
                if k in labels:
                    continue
                risk=plan.risk+sum(self.risk.get(q,0.) for q in cells)
                stale=plan.stale+sum(self.mind.cells[q].seen<self.mind.stale_since for q in cells)
                rank=(arrival,4.2*risk+.35*stale)
                if k in queued and queued[k]<=rank:
                    continue
                queued[k]=rank
                first=plan.first or (("wait",) if depart>self.tick else
                                     (("climb",dst) if climb else ("walk",direction(p,cells[0]),
                                       direction(*cells) if len(cells)==2 else 0)))
                item=Plan(arrival,plan.route+cells,first,risk,stale,plan.steps+(2 if climb else len(cells)),
                          plan.climbs+int(climb),used)
                heappush(queue,(arrival,4.2*risk+.35*stale,next(serial),dst,item))
        return routes


def return_trip(nav,plan,home):
    start=nav.mind.position
    p=plan.route[-1] if plan.route else start
    if nav.home(p):
        return 0,0,0
    if home is None:
        return None
    back=list(reversed((start,*plan.route)[:-1]))+list(home.route)
    now,spent=plan.arrival,plan.spent_phase
    steps=climbs=i=0
    while i<len(back):
        q=back[i]
        if q in nav.shortcuts.get(p,()):
            if nav.schedule.phase(now)==spent:
                now=nav.schedule.next_phase(now)
            spent=nav.schedule.phase(now)
            now+=3
            steps+=2
            climbs+=1
        elif nav.geometric_edge(p,q):
            if not nav.edge(p,q,now):
                now=nav.schedule.dawn(now)
            if nav.sprinter and now%3==2 and i+1<len(back) and nav.edge(q,back[i+1],now) and (
                    abs(q[0]-back[i+1][0])+abs(q[1]-back[i+1][1])==1):
                i+=1
                q=back[i]
                steps+=1
            now+=1
            steps+=1
        else:
            return None
        p=q
        i+=1
        if nav.home(p):
            return now-plan.arrival,steps,climbs
    return None


def estimate(plan,home,view,nav,shelter=None):
    schedule=nav.schedule
    n=view["needs"]
    duration=plan.arrival-view["tick"]
    back=return_trip(nav,plan,home)
    hours=None if back is None else back[0]
    daylight=(view["left"]-duration-(hours or 0)) if not view["night"] else None
    support=dict(ticks=duration,risk=plan.risk,stale=plan.stale,home_ticks=hours,
                 shelter_ticks=shelter,daylight_margin=daylight)
    if n is None:
        return dict(support,ration=0,energy=None,satiety=None,return_feasible=None)
    satiety=n["satiety"]-schedule.hunger_tick*duration-schedule.hunger_step*plan.steps
    energy=n["energy"]-schedule.energy_tick*duration-schedule.energy_step*(plan.steps-2*plan.climbs*int(not schedule.climb_walking_charge))-schedule.climb_energy*plan.climbs
    feasible=None
    if back is not None:
        elapsed,steps,climbs=back
        feasible=(plan.arrival+elapsed<=nav.limit and
                  energy>schedule.energy_tick*elapsed+schedule.energy_step*(steps-2*climbs*int(not schedule.climb_walking_charge))+schedule.climb_energy*climbs and
                  satiety+n["ration"]*schedule.meal>schedule.hunger_tick*elapsed+schedule.hunger_step*steps)
    return dict(support,ration=n["ration"],energy=round(energy,2),satiety=round(satiety,2),return_feasible=feasible)
