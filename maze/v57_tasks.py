"""Private commitments carried by the ordinary local speech channel."""
from dataclasses import asdict, dataclass, replace

from .v4_world import manhattan
from .v55_world import LocalDialogue, LocalKeyDialogue
from .v5_social import Proposal, TTL

KINDS=("rendezvous","expedition","escort","resource","food","evacuate")
MESSAGES={
    "TASK_ACCEPT":("I'll join you.","Count me in."),
    "TASK_REJECT":("I can't join you right now.","I'll sit this one out."),
    "TASK_COMPLETE":("I've finished my part of the plan.","My part is done."),
    "TASK_CANCEL":("I have to call off our plan.","I can't keep to the plan."),
    "ROUTE_UPDATE":("A planned passage is blocked.","The route we planned is blocked."),
}
PROPOSALS={
    "rendezvous":("Can we meet over here?","Let's meet at this spot."),
    "expedition":("Want to explore this way with me?","Can someone join this expedition?"),
    "escort":("Can you come with me?","I'd like company on this stretch."),
    "resource":("Let's get supplies at the Glade.","Can we meet at the food store?"),
    "food":("Could you bring a ration here?","Can you bring me some food?"),
    "evacuate":("Let's head for the exit together.","Can you meet me at the exit?"),
}
TTL.update({kind:34 for kind in ("TASK_PROPOSAL",*MESSAGES)})
LIFETIME=34


@dataclass(frozen=True)
class Plan:
    id: int
    kind: str
    target: tuple
    initiator: int
    partner: int
    created: int
    expires: int
    status: str
    start: tuple


class TaskProtocol:
    def __init__(self,n):
        super().__init__(n)
        self.tasks=[{} for _ in range(n)]

    def peers(self,w,i):
        reachable=self.reach(w,w.positions[i],w.rules.speech_range)
        return [j for j,p in enumerate(w.positions) if j!=i and w.active(j) and p in reachable]

    def base_offers(self,w,i):
        return super().offers(w,i)

    def offers(self,w,i):
        base=self.base_offers(w,i)
        if not w.active(i) or not w.rules.communication or w.tick-self.last[i]<w.rules.speech_cooldown:
            return base
        here=w.positions[i]
        peers=self.peers(w,i)
        own=self.tasks[i]
        options=[]
        for plan in own.values():
            if plan.expires<=w.tick:
                continue
            other=plan.partner if i==plan.initiator else plan.initiator
            if other not in peers:
                continue
            kind={"incoming":("TASK_ACCEPT","TASK_REJECT"),"committed":("TASK_CANCEL",),
                  "complete":("TASK_COMPLETE",)}.get(plan.status,())
            if plan.status=="committed" and ("ROUTE_BLOCKED" in self.facts[i]):
                cell,stamp=self.facts[i]["ROUTE_BLOCKED"]
                if stamp>=plan.created and w.tick-stamp<=5:
                    options.append(Proposal("ROUTE_UPDATE",cell,stamp,other,root=plan.id,task=plan.kind))
            options.extend(Proposal(k,plan.target,w.tick,other,root=plan.id,task=plan.kind) for k in kind)
        if peers and not any(p.status in ("offered","incoming","committed") for p in own.values()):
            # Both endpoint and corridor evidence come from the speaker's own scan.
            visible=[(here[0]+q[0],here[1]+q[1]) for q,(wall,_) in w.local[i]["tiles"].items()
                     if not wall and 2<=manhattan((0,0),q)<=4]
            ordered=sorted(visible,key=lambda p:(-min(manhattan(p,w.positions[j]) for j in peers),p))
            rank=lambda j:(j+w.tick//8)%len(w.positions)
            for j in [j for j in peers if rank(i)<rank(j)][:2]:
                targets=[]
                if ordered:
                    targets.append(("rendezvous",ordered[0]))
                    outside=[p for p in ordered if not w.home(p)]
                    if outside:
                        targets.append(("expedition",outside[0]))
                    if w.has_key(i) or w.health[i]<w.max_health[i]:
                        targets.append(("escort",ordered[0]))
                n=w.local[i]["needs"]
                if n and n["storage"] and n["storage"][1] and not n["ration"]:
                    targets.append(("resource",w.store))
                if n and n["satiety"]<40:
                    targets.append(("food",here))
                exit_fact=self.facts[i].get("EXIT_FOUND") or self.facts[i].get("EXIT_UNLOCKED")
                if w.opened and exit_fact:
                    targets.append(("evacuate",exit_fact[0]))
                options.extend(Proposal("TASK_PROPOSAL",p,w.tick,j,task=k) for k,p in targets)
        return base+[p for p in options if w.tick-self.sent[i].get(p.key(),-100)>=9][:14]

    def phrase(self,w,i,p,ident):
        lines=PROPOSALS[p.task] if p.kind=="TASK_PROPOSAL" else MESSAGES.get(p.kind)
        return lines[(w.seed+ident+i)%len(lines)] if lines else super().phrase(w,i,p,ident)

    def send(self,w,i,p):
        super().send(w,i,p)
        if p.task is None:
            return
        _,msg,_=self.queue[-1]
        task_id=msg["id"] if p.kind=="TASK_PROPOSAL" else p.root
        msg.update(task=p.task,task_id=task_id)
        w.events[-1].update(task=p.task,task_id=task_id)
        if p.kind=="TASK_PROPOSAL":
            self.tasks[i][task_id]=self.make_plan(w,task_id,p.task,p.cell,i,p.recipient,w.tick,
                                                     "offered",i)
        else:
            status={"TASK_ACCEPT":"committed","TASK_REJECT":"rejected","TASK_CANCEL":"cancelled",
                    "TASK_COMPLETE":"reported"}.get(p.kind)
            if status:
                self.tasks[i][task_id]=replace(self.tasks[i][task_id],status=status)

    def deliver(self,w):
        super().deliver(w)
        for i,own in enumerate(self.tasks):
            for ident in [k for k,p in own.items() if p.expires<=w.tick]:
                del own[ident]
            for e in self.arrivals[i]:
                if "task_id" not in e:
                    continue
                ident=e["task_id"]
                if e["type"]=="TASK_PROPOSAL":
                    own[ident]=self.make_plan(w,ident,e["task"],e["cell"],e["runner"],i,
                                               e["sent"],"incoming",i)
                elif ident in own:
                    own[ident]=self.receive_update(own[ident],e)
            for ident,p in list(own.items()):
                if p.status!="committed":
                    continue
                peer=p.partner if i==p.initiator else p.initiator
                result=self.completed(w,i,peer,p)
                if result is not None:
                    own[ident]=replace(p,status="complete")
                    w.event("task_complete",runner=i,peer=peer,task=p.kind,task_id=ident,cell=p.target,**result)

    @staticmethod
    def make_plan(w,ident,kind,target,initiator,partner,created,status,i):
        return Plan(ident,kind,target,initiator,partner,created,created+LIFETIME,status,w.positions[i])

    @staticmethod
    def receive_update(plan,event):
        status={"TASK_ACCEPT":"committed","TASK_REJECT":"rejected","TASK_CANCEL":"cancelled",
                "TASK_COMPLETE":"reported"}.get(event["type"])
        return replace(plan,status=status) if status else plan

    def completed(self,w,i,peer,p):
        if not w.active(i):
            return None
        at_target=manhattan(w.positions[i],p.target)<=1
        together=w.active(peer) and w.positions[peer] in self.reach(w,w.positions[i],2)
        complete=at_target and together and w.positions[i]!=p.start and manhattan(w.positions[peer],p.target)<=1
        if p.kind=="food":
            complete=any(e["kind"]=="give_food" and e["tick"]>=p.created and
                         e["runner"]==p.partner and e["receiver"]==p.initiator
                         for e in reversed(w.events[-40:]))
        elif p.kind=="resource":
            complete=at_target and together and bool(w.rations[i])
        return {} if complete else None

    def view_tasks(self,i,tick):
        return tuple(asdict(p) for p in self.tasks[i].values() if p.expires>tick)


class TaskDialogue(TaskProtocol,LocalDialogue):
    pass


class KeyTaskDialogue(TaskProtocol,LocalKeyDialogue):
    pass
