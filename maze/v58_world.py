"""Versioned task evidence, sharing the V5.7 maze and legality rules."""
from dataclasses import asdict, dataclass, replace

from .v4_world import manhattan
from .v57_tasks import KeyTaskDialogue, Plan, TaskDialogue
from .v57_world import KeyWorld57, Rules57, World57, setup57


@dataclass(frozen=True)
class Rules58(Rules57):
    outcome_tasks: bool = True


@dataclass(frozen=True)
class OutcomePlan(Plan):
    partner_reported: bool = False


def setup58(*args,**kwargs):
    return Rules58(**asdict(setup57(*args,**kwargs)))


class OutcomeTaskProtocol:
    def __init__(self,n):
        super().__init__(n)
        self.escort_trips={}

    def deliver(self,w):
        self.escort_trips={k:v for k,v in self.escort_trips.items() if v[2]>w.tick}
        super().deliver(w)

    @staticmethod
    def make_plan(w,ident,kind,target,initiator,partner,created,status,i):
        base=TaskDialogue.make_plan(w,ident,kind,target,initiator,partner,created,status,i)
        return OutcomePlan(**asdict(base))

    @staticmethod
    def receive_update(plan,event):
        if event["type"]=="TASK_COMPLETE":
            return replace(plan,partner_reported=True)
        if event["type"]=="TASK_ACCEPT" and plan.status!="offered":
            return plan
        if event["type"] in ("TASK_REJECT","TASK_CANCEL") and plan.status in ("complete","reported"):
            return plan
        return TaskDialogue.receive_update(plan,event)

    def completed(self,w,i,peer,p):
        if p.kind=="evacuate":
            return {"effect":"escaped"} if w.escaped[i] else None
        if not w.active(i):
            return None
        if p.kind=="rendezvous":
            near=all(manhattan(w.positions[j],p.target)<=1 for j in (i,peer))
            near=near and w.active(peer) and w.positions[peer] in self.reach(w,w.positions[i],2)
            return {"effect":"met"} if near else None
        if p.kind=="food":
            donor,recipient=p.partner,p.initiator
            for e in reversed(w.events):
                if e["tick"]<p.created:
                    break
                if e["kind"]=="give_food" and e["runner"]==donor and e["receiver"]==recipient:
                    return {"effect":"ration_received","provider":donor,"recipient":recipient}
            return None
        if p.kind=="resource":
            if w.rations[i] and w.positions[i]==p.target:
                return {"effect":"ration_secured"}
            return None
        if p.kind=="expedition":
            advanced=not w.home(w.positions[i]) and w.positions[i]!=p.start
            if advanced and w.active(peer) and w.positions[peer] in self.reach(w,w.positions[i],2):
                if manhattan(w.positions[i],p.target)<=1 and manhattan(w.positions[peer],p.target)<=2:
                    return {"effect":"reached_field_target"}
            return None
        if p.kind=="escort":
            carrier,helper=p.initiator,p.partner
            if not w.active(carrier) or not w.active(helper):
                return None
            if self.tasks[carrier].get(p.id) is None or self.tasks[helper].get(p.id) is None:
                return None
            distance=manhattan(w.positions[carrier],p.target)
            last,previous,expiry,progress=self.escort_trips.get(p.id,(w.tick,distance,p.expires,0))
            together=w.positions[helper] in self.reach(w,w.positions[carrier],2)
            if last<w.tick:
                if together:
                    progress+=max(0,previous-distance)
                self.escort_trips[p.id]=(w.tick,distance,expiry,progress)
            elif p.id not in self.escort_trips:
                self.escort_trips[p.id]=(last,previous,expiry,progress)
            if together and progress>=2 and distance<=1:
                return {"effect":"supported_progress","progress":progress,"key_carrier":w.has_key(carrier)}
        return None


class TaskDialogue58(OutcomeTaskProtocol,TaskDialogue):
    pass


class KeyTaskDialogue58(OutcomeTaskProtocol,KeyTaskDialogue):
    pass


class OutcomeWorld:
    def __init__(self,rules,seed):
        super().__init__(rules,seed)
        if rules.team_tasks and rules.outcome_tasks:
            prior=self.dialogue
            protocol=KeyTaskDialogue58 if rules.access_keys==2 else TaskDialogue58
            self.dialogue=protocol(rules.population)
            self.dialogue.facts=prior.facts
            self.local=self.scan()

    def view(self,i):
        v=super().view(i)
        if self.rules.team_tasks:
            v["known_capabilities"]={j:self.capabilities[j] for j,_,_ in v["team"]}
        return v


class World58(OutcomeWorld,World57):
    pass


class KeyWorld58(OutcomeWorld,KeyWorld57):
    pass


def make_world(rules,seed):
    return (KeyWorld58 if rules.access_keys==2 else World58)(rules,seed)
