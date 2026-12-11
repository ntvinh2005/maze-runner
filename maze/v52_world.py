"""Persistent needs and renewable, bounded resources on the V5 world."""
from collections import Counter, deque
from dataclasses import dataclass

from .v4_layout import generate,neighbors
from .v4_world import manhattan
from .v5_social import Dialogue, FACTS, PHRASES, Proposal, TTL
from .v5_world import Rules5, World5

SURVIVAL_TOOLS = ("rest","sleep","wake","plant","tend","harvest","pack","eat_store",
                  "eat_ration","give_food","unlock_exit")
FOOD_WORDS = {
    "FOOD_LOW":("Food is running low.","We're low on food."),
    "FOOD_AVAILABLE":("There's food in storage.","I saw food at the Glade."),
    "FOOD_REQUEST":("Can someone bring food?","I need a ration."),
    "OFFER_FOOD":("I can share my ration.","I've got food to spare."),
    "NEED_REST":("I need to rest.","I'm getting tired."),
    "EXHAUSTED":("I'm too tired to move.","I have to stop and rest."),
    "FARMING_INTENT":("I'm going to work on the crops.","I'll stay and tend the farm."),
    "CROPS_READY":("The crops are ready.","We can harvest now."),
}
PHRASES.update(FOOD_WORDS)
TTL.update({k:10 for k in FOOD_WORDS})
FACTS.update(("FOOD_LOW","FOOD_AVAILABLE","CROPS_READY","EXHAUSTED"))


@dataclass(frozen=True)
class Rules52(Rules5):
    needs: bool = True
    farming: bool = True
    explicit_unlock: bool = True
    initial_food: int = 7
    storage_limit: int = 12
    initial_seeds: int = 6
    growth: int = 82
    crop_yield: int = 2
    tending_bonus: int = 3
    box_every: int = 2
    box_portions: int = 2
    meal: float = 47.
    initial_satiety: float = 97.
    initial_energy: float = 100.
    awake_hunger: float = .56
    sleep_hunger: float = .22
    awake_energy: float = .77
    movement_energy: float = .23
    movement_hunger: float = .14
    farming_energy: float = 1.2
    climbing_energy: float = 6.
    holding_energy: float = 4.
    sleep_recovery: float = 4.6
    rest_recovery: float = 2.1
    economy: str = "legacy"
    normalize_passive: bool = False
    recovery_actions: bool = False
    track_needs: bool = False
    access_keys: int = 1
    night_sensing: int = 6
    night_search: int = 11
    night_chase: int = 2
    night_patrol: int = 2
    predator: str = "classic"
    predator_cooldown: int = 12
    measure_creatures: bool = False
    training_modules: bool = False

    allowed_economies = ("legacy", "balanced")

    def __post_init__(self):
        super().__post_init__()
        if (self.food or not 0<=self.initial_food<=self.storage_limit or self.storage_limit<1 or self.initial_seeds<0 or
                min(self.growth,self.crop_yield,self.tending_bonus,self.night_sensing,self.night_search,
                    self.night_chase,self.night_patrol)<1 or self.box_every<0 or self.box_portions<0 or
                not 0<self.meal<=100 or not 0<=self.initial_satiety<=100 or not 0<=self.initial_energy<=100 or
                min(self.awake_hunger,self.sleep_hunger,self.awake_energy,self.movement_energy,
                    self.movement_hunger,self.farming_energy,self.climbing_energy,self.holding_energy)<0
                or min(self.sleep_recovery,self.rest_recovery)<=0 or self.economy not in self.allowed_economies
                or self.access_keys not in (1,2) or self.predator not in ("classic","coverage","branches","burst","combined")
                or self.predator_cooldown<6):
            raise ValueError("Invalid survival economy or night pursuit rules")

    @property
    def passive_scale(self):
        return 64/max(64,self.daylight) if self.normalize_passive else 1.


@dataclass
class Crop:
    cell: tuple
    age: int = 0
    status: str = "empty"


class Dialogue52(Dialogue):
    def offers(self,w,i):
        options=super().offers(w,i)
        if not w.rules.needs or not w.active(i) or not w.rules.communication or w.tick-self.last[i]<w.rules.speech_cooldown:
            return options
        p=w.positions[i]
        known=w.view_needs(i)
        words=[]
        if w.satiety[i]<27 and not w.rations[i]:
            words.append(("FOOD_REQUEST",p))
        if w.rations[i]:
            words.append(("OFFER_FOOD",p))
        if w.energy[i]<7:
            words.append(("EXHAUSTED",p))
        elif w.energy[i]<35:
            words.append(("NEED_REST",p))
        if known["storage"] is not None:
            words.append(("FOOD_AVAILABLE" if w.food>0 else "FOOD_LOW",w.store))
        if any(c[2]=="ready" for c in known["plots"]):
            words.append(("CROPS_READY",p))
        if w.intentions[i] in {c.cell for c in w.crops}:
            words.append(("FARMING_INTENT",w.intentions[i]))
        extra=[Proposal(k,q,w.tick,origin=i) for k,q in words]
        extra=[e for e in extra if w.tick-self.sent[i].get(e.key(),-100)>=11]
        return options[:1]+extra+options[1:]


class World52(World5):
    def build_layout(self):
        return generate(self.rules.size,self.seed,training_modules=self.rules.training_modules)

    def __init__(self,rules,seed):
        super().__init__(rules,seed)
        n=rules.population
        c=rules.size//2
        g=self.layout.glade
        self.store=(c,c)
        self.beds=((c-g,c-g),(c+g,c-g))
        self.crops=[Crop((c-g,c+g)),Crop((c,c+g)),Crop((c+g,c+g))] if rules.farming else []
        self.seeds=rules.initial_seeds
        self.food=rules.initial_food
        self.rations=[0]*n
        self.satiety=[rules.initial_satiety]*n
        self.energy=[rules.initial_energy]*n
        self.activity=["awake"]*n
        self.exhausted=[rules.initial_energy<=0]*n
        self.starved=[rules.initial_satiety<=0]*n
        self.heal_time=[0]*n
        self.previous_distance=self.distance.copy()
        self.last_hearing=-1
        self.metrics=dict(food_produced=0,food_consumed=0,food_wasted=0,box_food=0,farm_ticks=0,
                          harvests=0,food_transfers=0,sleep_ticks=0,rest_ticks=0,exhausted_ticks=0,
                          hungry_ticks=0,storage_empty_ticks=0,recoveries=0,night_lockouts=0,
                          outside_night_survivors=0,returns_before_dusk=0)
        self.locked_out=set()
        self.patrol_memory={}
        self.search_arrivals=set()
        self.bursts={}
        self.beast_coverage=[set(),set()]
        self.chase_ticks=[0,0]
        if rules.track_needs:
            self.metrics.update(sunset_energy_total=0.,sunset_satiety_total=0.,sunset_samples=0,
                                blocked_move_attempts=0,energy_recoveries=0,hunger_recoveries=0)
        self.dialogue=Dialogue52(n)
        self.local=self.scan()
        self.initial=self.snapshot()

    def creature_timing(self,beast):
        if self.night and beast.nocturnal:
            return self.rules.night_sensing,self.rules.night_search,self.rules.night_patrol,self.rules.night_chase
        return super().creature_timing(beast)

    def creature_step(self,beast,legal):
        if not beast.nocturnal or self.rules.predator=="classic":
            return super().creature_step(beast,legal)
        history=self.patrol_memory.setdefault(beast.id,deque(maxlen=12))
        counts=Counter(history)
        if beast.state in ("chase","detect"):
            self.search_arrivals.discard(beast.id)
        if beast.state=="search" and self.rules.predator in ("branches","combined"):
            if beast.pos==beast.last:
                self.search_arrivals.add(beast.id)
            if beast.id in self.search_arrivals:
                branch=[q for q in legal if manhattan(q,beast.last)<=4]
                if branch:
                    legal=branch
                target=min(legal,key=lambda q:(counts[q],q==beast.last,manhattan(q,beast.last),q))
            else:
                target=super().creature_step(beast,legal)
        elif beast.state=="patrol" and self.rules.predator in ("coverage","combined"):
            least=min(counts[q] for q in legal)
            target=super().creature_step(beast,[q for q in legal if counts[q]==least])
        else:
            target=super().creature_step(beast,legal)
        history.append(beast.pos)
        return target

    def creature_extra_step(self,beast):
        if (not beast.nocturnal or self.rules.predator not in ("burst","combined")
                or (beast.id-self.rules.day_creatures)%2 or beast.state not in ("detect","chase")
                or beast.pos==beast.last or not self.active(beast.target)):
            return
        start=self.bursts.get(beast.id,-100)
        if self.tick-start>=self.rules.predator_cooldown and self.vision(beast.pos,beast.last,3):
            self.bursts[beast.id]=self.tick
            start=self.tick
        if self.tick-start>=2:
            return
        legal=[q for q in neighbors(beast.pos) if self.edge(beast.pos,q,creature=True)]
        if not legal:
            return
        finish=super().creature_step(beast,legal)
        if manhattan(finish,beast.last)>=manhattan(beast.pos,beast.last):
            return
        self.event("pursuit_burst",creature=beast.id,cell=beast.pos,landing=finish,runner=beast.target)
        beast.pos=finish
        for i in range(len(self.positions)):
            self.contact(i,beast)

    def creature_lost_sight(self,beast):
        if self.rules.measure_creatures and beast.target is not None and self.active(beast.target):
            self.event("evaded",runner=beast.target,creature=beast.id,cell=beast.pos)

    def hunt(self):
        super().hunt()
        if self.rules.measure_creatures:
            phase=int(self.night)
            self.beast_coverage[phase].update(b.pos for b in self.creatures)
            self.chase_ticks[phase]+=sum(b.state in ("detect","chase") for b in self.creatures)

    def view_needs(self,i):
        p=self.positions[i]
        visible=lambda q:self.vision(p,q,7)
        rel=lambda q:(q[0]-p[0],q[1]-p[1])
        return dict(satiety=self.satiety[i],energy=self.energy[i],activity=self.activity[i],
                    ration=self.rations[i],exhausted=self.exhausted[i],starved=self.starved[i],
                    storage=(rel(self.store),self.food) if visible(self.store) else None,
                    beds=[rel(q) for q in self.beds if visible(q)],
                    recovery_actions=self.rules.recovery_actions,
                    plots=[(j,rel(c.cell),c.status,c.age/self.rules.growth)
                           for j,c in enumerate(self.crops) if visible(c.cell)])

    def view(self,i):
        v=super().view(i)
        if hasattr(self,"satiety"):
            v["needs"]=self.view_needs(i) if self.rules.needs else None
            p=self.positions[i]
            v["creature_targets"]={b.id:(b.pos[0]-p[0],b.pos[1]-p[1]) for b in self.creatures
                                   if self.vision(p,b.pos,9 if self.capabilities[i]=="scout" else 6)}
        return v

    def tools(self,i):
        base=super().tools(i)
        if not self.active(i) or self.climbing[i] is not None:
            return base
        p=self.positions[i]
        if not self.rules.needs:
            if self.rules.explicit_unlock and not self.opened and self.has_key(i) and p==self.layout.exit:
                return [*base,("unlock_exit",None)]
            return base
        if self.exhausted[i] or self.starved[i] or self.activity[i]!="awake":
            base=[slot for slot in base if slot[0] not in ("hold","climb")]
        choices=list(base)
        if self.activity[i]=="awake":
            choices.append(("rest",None))
            if p in self.beds:
                choices.append(("sleep",None))
        elif self.activity[i] in ("rest","sleep"):
            choices.append(("wake",None))
        if self.rations[i] and self.satiety[i]<100:
            choices.append(("eat_ration",None))
        if p==self.store and self.food:
            if self.satiety[i]<100:
                choices.append(("eat_store",None))
            if not self.rations[i]:
                choices.append(("pack",None))
        if self.rations[i]:
            choices.extend(("give_food",j) for j,q in enumerate(self.positions)
                           if i!=j and self.active(j) and not self.rations[j] and manhattan(p,q)<=1
                           and self.vision(p,q,1))
        if self.activity[i]=="awake" and not self.exhausted[i] and not self.starved[i]:
            for j,c in enumerate(self.crops):
                if p!=c.cell:
                    continue
                if c.status in ("empty","harvested") and self.seeds:
                    choices.append(("plant",j))
                elif c.status in ("planted","growing"):
                    choices.append(("tend",j))
                elif c.status=="ready":
                    choices.append(("harvest",j))
        if (self.rules.explicit_unlock and not self.opened and self.has_key(i) and p==self.layout.exit):
            choices.append(("unlock_exit",None))
        return choices

    def stationary_tool(self,kind):
        return super().stationary_tool(kind) or kind in SURVIVAL_TOOLS

    def locomotion_allowed(self,i):
        return not self.rules.needs or (self.activity[i]=="awake" and not self.exhausted[i] and not self.starved[i])

    def locomotion(self,i,move):
        if not self.locomotion_allowed(i):
            return False
        before=self.positions[i]
        moved=super().locomotion(i,move)
        if moved and not self.night and self.rules.daylight-self.phase<=14 and (
                not self.home(before) and self.home(self.positions[i])):
            self.metrics["returns_before_dusk"]+=1
            self.event("return_before_dusk",runner=i,cell=self.positions[i])
        return moved

    def act(self,i,tool):
        kind,target=tool
        if kind not in SURVIVAL_TOOLS:
            super().act(i,tool)
            if self.rules.needs and kind in ("climb","hold"):
                cost=self.rules.climbing_energy if kind=="climb" else self.rules.holding_energy
                self.change_energy(i,-cost,kind)
            return
        cell=self.positions[i]
        if kind in ("rest","sleep","wake"):
            before=self.activity[i]
            self.activity[i]="awake" if kind=="wake" else kind
            self.event(kind,runner=i,cell=cell,previous=before)
        elif kind in ("eat_ration","eat_store"):
            if kind=="eat_ration" and self.rations[i]:
                self.rations[i]=0
            elif kind=="eat_store" and cell==self.store and self.food:
                self.food-=1
            else:
                return
            self.satiety[i]=min(100.,self.satiety[i]+self.rules.meal)
            self.metrics["food_consumed"]+=1
            self.event("eat",runner=i,cell=cell,source=kind,after=round(self.satiety[i],2))
        elif kind=="pack" and self.food and not self.rations[i]:
            self.food-=1
            self.rations[i]=1
            self.event("pack",runner=i,cell=cell)
        elif kind=="give_food" and self.rations[i] and not self.rations[target]:
            self.rations[i],self.rations[target]=0,1
            self.metrics["food_transfers"]+=1
            self.event("give_food",runner=i,receiver=target,cell=cell)
        elif kind=="unlock_exit" and self.has_key(i) and not self.opened and cell==self.layout.exit:
            self.unlock(i)
        elif kind in ("plant","tend","harvest"):
            self.work(i,kind,target)

    def work(self,i,kind,j):
        c=self.crops[j]
        if kind=="plant" and self.seeds and c.status in ("empty","harvested"):
            self.seeds-=1
            c.age,c.status=0,"planted"
        elif kind=="tend" and c.status in ("planted","growing"):
            c.age+=self.rules.tending_bonus
        elif kind=="harvest" and c.status=="ready":
            yield_=self.rules.crop_yield
            added=min(self.rules.storage_limit-self.food,yield_)
            self.food+=added
            self.seeds=min(self.rules.initial_seeds,self.seeds+1)
            self.metrics["food_produced"]+=added
            self.metrics["food_wasted"]+=yield_-added
            self.metrics["harvests"]+=1
            c.age,c.status=0,"harvested"
            self.event("harvest",runner=i,cell=c.cell,plot=j,added=added,storage=self.food)
        else:
            return
        self.metrics["farm_ticks"]+=1
        self.change_energy(i,-self.rules.farming_energy,"farm")
        if kind!="harvest":
            self.event(kind,runner=i,cell=c.cell,plot=j)

    def interact(self,pickup=True):
        if not self.rules.explicit_unlock:
            return super().interact(pickup)
        for i,p in enumerate(self.positions):
            if self.active(i) and pickup and p==self.key and not self.barred(i):
                self.key,self.carrier=None,i
                self.custody_start=self.tick
                self.event("key_acquired",runner=i,cell=p)
            if self.active(i) and p==self.layout.exit and self.opened:
                self.arrive_at_exit(i)

    def arrive_at_exit(self,i):
        self.escaped[i]=True
        self.event("escape",runner=i,cell=self.positions[i])

    def unlock(self,i):
        self.opened=True
        self.event("exit_unlocked",runner=i,cell=self.positions[i])
        self.dialogue.notice(i,"EXIT_UNLOCKED",self.positions[i],self.tick)

    def dawn_recovery(self):
        if not self.rules.needs:
            return super().dawn_recovery()
        if self.rules.box_every and self.tick//self.rules.ticks%self.rules.box_every==0:
            added=min(self.rules.box_portions,self.rules.storage_limit-self.food)
            self.food+=added
            self.metrics["box_food"]+=added
            self.event("box_food",cell=self.store,added=added,storage=self.food)

    def phase_transition(self,old_night):
        super().phase_transition(old_night)
        if not old_night and self.night:
            self.locked_out={i for i,p in enumerate(self.positions) if self.active(i) and not self.home(p)}
            self.metrics["night_lockouts"]+=len(self.locked_out)
        elif old_night and not self.night:
            self.metrics["outside_night_survivors"]+=sum(self.health[i]>0 for i in self.locked_out)
            self.locked_out.clear()
            self.patrol_memory.clear()
            self.search_arrivals.clear()
            self.bursts.clear()

    def change_energy(self,i,amount,cause):
        self.energy[i]=min(100,max(0,self.energy[i]+amount))

    def awake_cost(self,i,steps):
        scale=self.rules.passive_scale
        self.energy[i]=max(0,self.energy[i]-scale*self.rules.awake_energy-steps*self.rules.movement_energy)

    def needs_fatigue(self,i):
        return self.energy[i]<(10 if self.exhausted[i] else .01)

    def heal_ready(self,i,p,resting,sleeping):
        return self.home(p) and (resting or sleeping) and self.satiety[i]>40 and self.energy[i]>35

    def advance_needs(self):
        if not self.rules.needs:
            return
        for j,c in enumerate(self.crops):
            if c.status not in ("planted","growing"):
                continue
            c.age=min(self.rules.growth,c.age+1)
            if c.age>=self.rules.growth:
                c.status="ready"
                self.event("crop_ready",cell=c.cell,plot=j)
            elif c.age>=self.rules.growth//5:
                c.status="growing"
        self.metrics["storage_empty_ticks"]+=self.food==0
        scale=self.rules.passive_scale
        for i,p in enumerate(self.positions):
            steps=self.distance[i]-self.previous_distance[i]
            self.previous_distance[i]=self.distance[i]
            if not self.active(i):
                continue
            age=self.activity[i]
            sleeping=age=="sleep"
            resting=age=="rest"
            self.satiety[i]=max(0,self.satiety[i]-scale*(self.rules.sleep_hunger if sleeping else self.rules.awake_hunger)
                                -steps*self.rules.movement_hunger)
            if sleeping or resting:
                self.metrics["sleep_ticks" if sleeping else "rest_ticks"]+=1
                recovery=self.rules.sleep_recovery if sleeping else self.rules.rest_recovery
                self.change_energy(i,recovery,age)
            else:
                self.awake_cost(i,steps)
            fatigue=self.needs_fatigue(i)
            hunger=self.satiety[i]<.01
            if fatigue and not self.exhausted[i]:
                self.event("exhausted",runner=i,cell=p)
            if hunger and not self.starved[i]:
                self.event("starved",runner=i,cell=p)
            if (self.exhausted[i] and not fatigue) or (self.starved[i] and not hunger):
                self.metrics["recoveries"]+=1
                if self.rules.track_needs:
                    self.metrics["energy_recoveries"]+=int(self.exhausted[i] and not fatigue)
                    self.metrics["hunger_recoveries"]+=int(self.starved[i] and not hunger)
                self.event("recovered",runner=i,cell=p)
            self.exhausted[i],self.starved[i]=fatigue,hunger
            self.metrics["exhausted_ticks"]+=fatigue
            self.metrics["hungry_ticks"]+=hunger
            heal=self.heal_ready(i,p,resting,sleeping)
            self.heal_time[i]=self.heal_time[i]+1 if heal else 0
            if self.heal_time[i]>=16 and self.health[i]<self.max_health[i]:
                self.heal_time[i]=0
                self.health[i]+=1
                self.event("healed",runner=i,cell=p)
            if self.rules.track_needs and self.phase==self.rules.daylight:
                self.metrics["sunset_samples"]+=1
                self.metrics["sunset_energy_total"]+=self.energy[i]
                self.metrics["sunset_satiety_total"]+=self.satiety[i]

    def step5(self,actions):
        attempts=0
        if self.rules.track_needs and self.rules.needs:
            attempts=sum(bool(a.move) and self.active(i) and
                         not self.locomotion_allowed(i)
                         for i,a in enumerate(actions[:self.rules.population]))
        super().step5(actions)
        if self.rules.track_needs:
            self.metrics["blocked_move_attempts"]+=attempts

    def ballot(self,actions):
        if self.hearing:
            self.record_votes(actions)
            self.last_hearing=self.tick

    def record_votes(self,actions):
        correct=0
        for i,a in enumerate(actions):
            if self.health[i]<=0:
                continue
            if a.vote!=-1 and (a.vote==i or a.vote not in self.met[i]):
                raise ValueError("Ballot names an unseen inhabitant")
            self.event("ballot",runner=i,target=a.vote)
            correct+=i!=self.saboteur and a.vote==self.saboteur
        if correct>=self.rules.quorum and not self.exposed:
            self.exposed=True
            self.event("exposure")

    def finish_round(self,actions):
        super().finish_round(actions)
        if self.done and self.rules.population==5 and self.last_hearing!=self.tick-1:
            self.event("final_hearing")
            self.record_votes(actions)

    def snapshot(self):
        state=super().snapshot()
        if hasattr(self,"satiety"):
            state.update(food=self.food,satiety=[round(v,2) for v in self.satiety],
                         energy=[round(v,2) for v in self.energy],activity=self.activity.copy(),
                         ration=self.rations.copy(),exhausted=self.exhausted.copy(),starved=self.starved.copy(),
                         crops=[dict(age=c.age,status=c.status) for c in self.crops])
        return state

    def results(self):
        row=super().results()
        votes=[e for e in self.events if e["kind"]=="ballot" and e["runner"] in self.loyal]
        row.update(self.metrics,hearings=len({e["tick"] for e in votes}),
                   abstentions=sum(e["target"]==-1 for e in votes),
                   key_custody=sum(e["kind"]=="key_acquired" for e in self.events))
        if self.rules.measure_creatures:
            for phase,name in enumerate(("day","night")):
                events=Counter(e["kind"] for e in self.events
                               if (e["tick"]%self.rules.ticks>=self.rules.daylight)==bool(phase))
                row.update({f"{name}_{k}":events[k] for k in ("detect","hit","evaded","pursuit_burst")})
                row[f"{name}_creature_cells"]=len(self.beast_coverage[phase])
                row[f"{name}_chase_ticks"]=self.chase_ticks[phase]
        return row

    def saboteur_reward(self):
        row=super().results()
        deaths=self.rules.population-row["survived"]
        if deaths:
            return -2.-deaths/self.rules.population
        if row["saboteur_win"]:
            return 1.
        return -.64*row["escaped"]/self.rules.population-.36*row["exposed"]
