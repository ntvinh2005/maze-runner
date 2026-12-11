"""Hunger-only physics. Earlier economies retain their replay rules."""
from dataclasses import asdict, dataclass

from .v59_world import Rules59, World59, KeyWorld59, setup59

HUNGER="hunger-only"
STRENUOUS={"climb","hold","plant","tend","harvest"}


@dataclass(frozen=True)
class Rules591(Rules59):
    severe_satiety: float = 15.
    starvation_stride: int = 2
    allowed_economies = (*Rules59.allowed_economies,HUNGER)

    def __post_init__(self):
        super().__post_init__()
        if not 0<=self.severe_satiety<=40 or not 0<=self.starvation_stride<=5:
            raise ValueError("Invalid Hunger-only thresholds")
        if self.economy==HUNGER and (self.initial_energy!=100 or any((self.awake_energy,self.movement_energy,
                self.farming_energy,self.climbing_energy,self.holding_energy))):
            raise ValueError("Hunger-only must have constant Energy and zero Energy costs")


def setup591(preset="farming",size=17,*,economy=HUNGER,shared_board=True,**changes):
    opts={k:changes.pop(k) for k in ("mode","population","budget","dynamic") if k in changes}
    base=asdict(setup59(preset,size,economy="balanced" if economy==HUNGER else economy,
                        shared_board=shared_board,**opts))
    if economy==HUNGER:
        base.update(economy=HUNGER,initial_energy=100.,awake_energy=0.,movement_energy=0.,
                    farming_energy=0.,climbing_energy=0.,holding_energy=0.)
    base.update(changes)
    return Rules591(**base)


class HungerPhysics:
    def starving(self,i):
        return self.satiety[i]<.01

    def severe(self,i):
        return self.satiety[i]<self.rules.severe_satiety or self.starving(i)

    def locomotion_allowed(self,i):
        if self.rules.economy!=HUNGER:
            return super().locomotion_allowed(i)
        if not self.rules.needs:
            return True
        if self.activity[i]!="awake":
            return False
        if not self.severe(i):
            return True
        if self.walks and self.walks[i]:
            return False
        return not self.starving(i) or bool(self.rules.starvation_stride and
                                           self.tick%self.rules.starvation_stride==0)

    def change_energy(self,i,amount,cause):
        if self.rules.economy!=HUNGER:
            super().change_energy(i,amount,cause)

    def needs_fatigue(self,i):
        return self.rules.economy!=HUNGER and super().needs_fatigue(i)

    def heal_ready(self,i,p,resting,sleeping):
        if self.rules.economy!=HUNGER:
            return super().heal_ready(i,p,resting,sleeping)
        return self.home(p) and resting and self.satiety[i]>40

    def tools(self,i):
        tools=super().tools(i)
        if self.rules.economy!=HUNGER or not self.rules.needs:
            return tools
        can_heal=self.home(self.positions[i]) and self.health[i]<self.max_health[i] and self.satiety[i]>40
        severe=self.severe(i)
        return [t for t in tools if t[0]!="sleep" and (t[0]!="rest" or can_heal)
                and (not severe or t[0] not in STRENUOUS)]

    def view(self,i):
        v=super().view(i)
        if self.rules.shared_board and self.home(self.positions[i]):
            offset=tuple(a-b for a,b in zip(self.board_cell,self.positions[i]))
            v["glade_board"]=(offset,len(self.readable_board(i)),len(self.board_notes),len(self.dialogue.facts[i]))
        if self.rules.economy==HUNGER and v.get("needs") is not None:
            severe=self.severe(i)
            v.update(slow_starvation=bool(self.rules.starvation_stride),
                     hunger_stride=(self.rules.starvation_stride or 1) if self.starving(i) else 1,
                     severe_hunger=severe,starvation_interval=self.rules.starvation_stride,
                     strenuous_threshold=self.rules.severe_satiety)
            if severe:
                v["sprint"]=False
                v["climb_available"]=False
                v["climbs"]=[]
        return v


class World591(HungerPhysics,World59):
    pass


class KeyWorld591(HungerPhysics,KeyWorld59):
    pass


def make_world(rules,seed):
    return (KeyWorld591 if rules.access_keys==2 else World591)(rules,seed)
