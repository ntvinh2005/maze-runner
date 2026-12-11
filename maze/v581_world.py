"""Local mission contracts on the unchanged V5.8 survival world."""
from dataclasses import asdict, dataclass, replace

from .v4_layout import flood
from .v4_world import manhattan
from .v58_world import KeyWorld58, Rules58, TaskDialogue58, KeyTaskDialogue58, World58, setup58


@dataclass(frozen=True)
class Rules581(Rules58):
    mission_contracts: bool = True


def setup581(*args,**kwargs):
    return Rules581(**asdict(setup58(*args,**kwargs)))


class MissionContracts:
    def __init__(self,n):
        super().__init__(n)
        self.route_cache={}

    def known_exit(self,i):
        entry=self.facts[i].get("EXIT_FOUND") or self.facts[i].get("EXIT_UNLOCKED")
        if entry:
            return entry[0]
        heard=self.landmarks[i].get("EXIT_FOUND") or self.landmarks[i].get("EXIT_UNLOCKED")
        return heard["cell"] if heard else None

    def offers(self,w,i):
        offers=super().offers(w,i)
        exit_at=self.known_exit(i)
        revised=[]
        for p in offers:
            if p.kind!="TASK_PROPOSAL" or p.task!="escort":
                revised.append(p)
            elif w.has_key(i) and not w.opened and exit_at is not None:
                candidate=replace(p,cell=exit_at)
                if w.tick-self.sent[i].get(candidate.key(),-100)>=9:
                    revised.append(candidate)
        return revised

    def deliver(self,w):
        self.route_cache.clear()
        super().deliver(w)

    def completed(self,w,i,peer,p):
        if p.kind!="escort":
            return super().completed(w,i,peer,p)
        carrier,helper=p.initiator,p.partner
        if not all(w.active(j) or w.escaped[j] for j in (carrier,helper)):
            return None
        if not w.opened and not w.has_key(carrier):
            return None
        if not all(p.id in self.tasks[j] for j in (carrier,helper)):
            return None
        if not all(self.tasks[j][p.id].status in ("committed","complete","reported") for j in (carrier,helper)):
            return None
        if p.target not in self.route_cache:
            self.route_cache[p.target]=flood(w.board,p.target)
        distances=self.route_cache[p.target]
        cell=w.positions[carrier]
        old=self.escort_trips.get(p.id)
        if old is None:
            old=(w.tick,cell,p.expires,0)
        last,prior,expiry,best=old
        together=(w.positions[helper] in self.reach(w,cell,2) and
                  all(manhattan(w.positions[j],cell)<=3 for j in (carrier,helper)))
        if last<w.tick or p.id not in self.escort_trips:
            # Compare against the best actual position reached in company.
            origin=self.tasks[carrier][p.id].start
            if together and prior!=cell and origin in distances and cell in distances:
                best=max(best,distances[origin]-distances[cell])
                w.event("escort_step",task_id=p.id,runner=helper,carrier=carrier,cell=cell,
                        objective=p.target,progress=best)
            self.escort_trips[p.id]=(w.tick,cell,expiry,best)
        if best>=2 and together and cell==p.target and w.opened:
            return {"effect":"mission_escort","progress":best,"key_carrier":carrier}
        return None


class Dialogue581(MissionContracts,TaskDialogue58):
    pass


class KeyDialogue581(MissionContracts,KeyTaskDialogue58):
    pass


class SkillWorld:
    def __init__(self,rules,seed):
        self.food_receipts={}
        super().__init__(rules,seed)
        if rules.team_tasks and rules.mission_contracts:
            old=self.dialogue
            self.dialogue=(KeyDialogue581 if rules.access_keys==2 else Dialogue581)(rules.population)
            self.dialogue.facts=old.facts
            self.local=self.scan()

    def view(self,i):
        v=super().view(i)
        if v.get("needs") is not None:
            v["needs"]["received_ration"]=bool(v["needs"]["ration"] and i in self.food_receipts)
        return v

    def act(self,i,tool):
        kind,peer=tool
        transferred=(kind=="give_food" and self.rules.needs and
                     self.rations[i] and not self.rations[peer])
        super().act(i,tool)
        if transferred and self.rations[peer]:
            self.food_receipts[peer]=self.tick
        if kind in ("pack","eat_ration"):
            self.food_receipts.pop(i,None)


class World581(SkillWorld,World58):
    pass


class KeyWorld581(SkillWorld,KeyWorld58):
    pass


def make_world(rules,seed):
    return (KeyWorld581 if rules.access_keys==2 else World581)(rules,seed)
