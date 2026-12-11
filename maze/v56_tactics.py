"""Short tactical lookahead over observable creatures and remembered local floor."""
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache

from .v4_agents import translate
from .v4_world import manhattan
from .world import MOVES

STATIONARY = {"hold","climb","rest","sleep","wake","plant","tend","harvest","pack",
              "eat_store","eat_ration","give_food","unlock_exit","leave_maze"}
CRITICAL_TOOLS = {"hold","climb","unlock_exit","leave_maze","eat_ration","eat_store"}


@dataclass(frozen=True)
class Step:
    move: int = 0
    boost: int = 0
    tool: int = 0


class Evasion:
    def __init__(self,nav,v,observations,goal,horizon=4,forecast=True):
        self.nav=nav
        self.view=v
        self.tick=v["tick"]
        self.goal=goal
        self.horizon=horizon
        self.forecast=forecast
        self.danger_weight=1.3 if v["health"]==1 else 1.
        self.observations=tuple((k,p,age) for k,(p,age) in sorted(observations.items())
                                if nav.tick-age<=1 and manhattan(nav.mind.position,p)<=6)

    @lru_cache(maxsize=1024)
    def paths(self,start,tick,creature):
        reached={start:0}
        fringe=deque([start])
        while fringe:
            p=fringe.popleft()
            if reached[p]==7:
                continue
            for d in MOVES[1:]:
                q=translate(p,d)
                if q not in reached and self.nav.edge(p,q,tick,creature):
                    reached[q]=reached[p]+1
                    fringe.append(q)
        return reached

    def choices(self,p,tick):
        stagger=max(0,self.view["stagger"]-(tick-self.tick))
        if stagger and (stagger-1)%2==0:
            return [(Step(),(p,))]
        out=[(Step(),(p,))]
        for i,d in enumerate(MOVES[1:],1):
            q=translate(p,d)
            if not self.nav.edge(p,q,tick):
                continue
            out.append((Step(i),(q,)))
            if self.nav.sprinter and not stagger and tick%3==2:
                for j,u in enumerate(MOVES[1:],1):
                    r=translate(q,u)
                    if r!=p and self.nav.edge(q,r,tick):
                        out.append((Step(i,j),(q,r)))
        return out

    def outcome(self,start,landings,tick,tracks,restraint=None):
        p=landings[-1]
        score=0.
        evolved=[]
        attack=tick+1
        immune=max(0,self.view["stagger"]-(tick-self.tick)-1)>0
        for creature,hypotheses in tracks:
            new=defaultdict(float)
            for q,mass in hypotheses:
                if creature==restraint:
                    new[q]+=mass
                    continue
                if not self.creature_present(creature,tick):
                    continue
                if q in landings and not immune and not self.nav.home(q):
                    score+=9*mass
                if not self.creature_present(creature,attack):
                    continue
                nocturnal=(creature>=self.nav.schedule.day_creatures and self.nav.schedule.night(attack))
                period=self.nav.schedule.chase_night if nocturnal else 2
                sensing=self.nav.schedule.night_sensing if nocturnal else self.nav.schedule.day_sensing
                dist=self.paths(p,attack,True) if not self.nav.home(p) else {}
                nearby=dist.get(q,12)
                tracking=nearby<=sensing and nearby<=manhattan(p,q)+2
                if tracking and (attack+creature)%period==0:
                    legal=[translate(q,d) for d in MOVES[1:] if self.nav.edge(q,translate(q,d),attack,True)]
                    legal.sort(key=lambda r:(dist.get(r,11),r))
                    if self.forecast and legal:
                        # Allow non-greedy turns and loss of detection near corners.
                        new[legal[0]]+=.77*mass
                        if len(legal)>1:
                            new[legal[1]]+=.14*mass
                            new[q]+=.09*mass
                        else:
                            new[q]+=.23*mass
                    else:
                        new[q]+=mass
                else:
                    new[q]+=mass
            support=sorted(new.items(),key=lambda item:(-item[1],item[0]))[:4]
            evolved.append((creature,tuple(support)))
            for q,mass in support:
                distance=manhattan(p,q)
                if not self.nav.home(p):
                    if not distance and not immune:
                        score+=8*mass
                    elif distance<=2:
                        shortest=self.paths(p,attack,True).get(q,9)
                        if shortest<=2:
                            score+=(.90 if shortest==1 else .29)*mass
        if not self.nav.home(p):
            neighbors=sum(self.nav.edge(p,translate(p,d),attack) for d in MOVES[1:])
            if neighbors<=1:
                score+=.19
        score*=self.danger_weight
        score+=.11*(manhattan(p,self.goal)-manhattan(start,self.goal))
        score+=.065*(start==p and start!=self.goal)
        return score,tuple(evolved)

    def creature_present(self,creature,tick):
        return True

    def protected_tool(self,kind,position):
        return kind in CRITICAL_TOOLS

    def hold_at_depth(self,hold,depth):
        return hold if depth<3 else None

    def search(self,baseline,tools):
        if not self.observations:
            return baseline,None
        p=self.nav.mind.position
        n=self.view["needs"]
        kind=tools[baseline.tool][0]
        if self.protected_tool(kind,p) or self.view["climbing"] or n and (n["exhausted"] or (n["starved"] and not self.view.get("slow_starvation"))):
            return baseline,None
        tracks=tuple((j,((q,1. if age==self.tick else .58),)) for j,q,age in self.observations)
        if n and n["activity"]!="awake":
            wake=next((i for i,(k,_) in enumerate(tools) if k=="wake"),None)
            if wake is not None and kind!="wake" and min(manhattan(p,q) for _,q,_ in self.observations)<=2:
                return Step(tool=wake),dict(reason="wake-near-threat")
            return baseline,None
        default=next((path for step,path in self.choices(p,self.tick)
                      if (step.move,step.boost)==(baseline.move,baseline.boost)),(p,))
        if kind in STATIONARY:
            default=(p,)
        first=[(baseline,default)]
        first.extend((step,path) for step,path in self.choices(p,self.tick) if step!=baseline)
        first.extend((Step(tool=i),(p,)) for i,(k,_) in enumerate(tools) if k=="hold")
        finals=[]
        for step,path in first:
            hold=tools[step.tool][1] if tools[step.tool][0]=="hold" else None
            penalty,live=self.outcome(p,path,self.tick,tracks,hold)
            beam=[(penalty,path[-1],live)]
            for depth in range(1,self.horizon):
                states=[]
                for score,cell,projected in beam:
                    for _,points in self.choices(cell,self.tick+depth):
                        delta,result=self.outcome(cell,points,self.tick+depth,projected,self.hold_at_depth(hold,depth))
                        states.append((score+.69**depth*delta,points[-1],result))
                beam=sorted(states,key=lambda x:x[0])[:3]
            finals.append((beam[0][0],penalty,step))
        prior=finals[0]
        best=min(finals,key=lambda item:item[0])
        if best[2]!=baseline and (prior[0]-best[0]>.42 or prior[1]-best[1]>.6):
            return best[2],dict(reason="evasion",before=round(prior[1],2),after=round(best[1],2))
        return baseline,None


class HungerEvasion(Evasion):
    """A walk-only forecast using the actor's observed physical constraints."""
    def __init__(self,nav,v,observations,goal,adaptive=False):
        close=sum(age==v["tick"] and manhattan(nav.mind.position,pos)<=3
                  for pos,age in observations.values())
        super().__init__(nav,v,observations,goal,horizon=5 if adaptive and close else 4)

    def creature_present(self,creature,tick):
        return (creature<self.nav.schedule.day_creatures or
                self.nav.schedule.night(self.tick) and self.nav.schedule.night(tick) and
                self.tick//self.nav.schedule.cycle==tick//self.nav.schedule.cycle)

    def protected_tool(self,kind,position):
        if kind in ("eat_store","eat_ration","unlock_exit"):
            # Compare an immediate emergency alternative only against a direct,
            # nearby observation. A starving runner can still eat when blocked.
            return (bool((self.view["needs"] or {}).get("starved")) or
                    not any(age==self.tick and manhattan(position,q)<=2 for _,q,age in self.observations))
        return super().protected_tool(kind,position)

    def choices(self,p,tick):
        if self.nav.walk_tick(tick)!=tick or tick>=self.nav.limit:
            return [(Step(),(p,))]
        choices=super().choices(p,tick)
        # A conservative bound for hypothetical future satiety. The first tick
        # uses the actual observed satiety, including the world's sprint mask.
        satiety=(self.view["needs"] or {}).get("satiety",100.)
        elapsed=tick-self.tick
        schedule=self.nav.schedule
        satiety-=elapsed*(schedule.hunger_tick+2*schedule.hunger_step)
        stride=self.view.get("starvation_interval",1)
        if satiety<.01 and (not stride or tick%stride):
            return [(Step(),(p,))]
        if satiety<self.view.get("strenuous_threshold",15.):
            return [(step,path) for step,path in choices if not step.boost]
        return choices
