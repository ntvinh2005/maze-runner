"""Two independent access keys and witnessed handoff rules for Hidden Warden."""
from dataclasses import dataclass, field

from .v4_layout import flood
from .v4_world import manhattan
from .v5_social import FACTS, PHRASES, TTL, Proposal
from .v5_world import CHARACTERS
from .v52_world import Dialogue52, World52

KEY_TOOLS = ("request_key", "handover_key", "refuse_key")
KEY_REPORTS = {
    "KEY_REFUSAL": ("I saw {name} refuse to hand over a key.", "{name} turned down a key handoff."),
    "KEY_WITHHELD": ("{name} kept the key after being asked.", "I saw {name} ignore a key handoff request."),
}
PHRASES.update(KEY_REPORTS)
TTL.update({kind: 18 for kind in KEY_REPORTS})
FACTS.update(KEY_REPORTS)


@dataclass
class AccessKey:
    id: int
    cell: tuple | None
    carrier: int | None = None
    received: int = -1
    previous: int | None = None
    release: int = 0
    offer: tuple | None = None


@dataclass
class Handoff:
    key: AccessKey
    requester: int
    carrier: int
    deadline: int
    witnesses: set = field(default_factory=set)


class KeyDialogue(Dialogue52):
    def offers(self,world,i):
        options=super().offers(world,i)
        if not world.rules.communication or not world.active(i) or world.tick-self.last[i]<world.rules.speech_cooldown:
            return options
        fresh=next((e for e in reversed(world.witnessed[i]) if world.tick-e["tick"]<=TTL[e["report"]]),None)
        if fresh is not None:
            proposal=Proposal(fresh["report"],fresh["cell"],fresh["tick"],origin=i,subject=fresh["runner"])
            if world.tick-self.sent[i].get(proposal.key(),-100)>=12:
                return [*options[:1],proposal,*options[1:]]
        return options

    def phrase(self,world,i,p,ident):
        phrase=super().phrase(world,i,p,ident)
        return phrase.format(name=CHARACTERS[p.subject]) if p.kind in KEY_REPORTS else phrase


class KeyCouncilWorld(World52):
    def __init__(self,rules,seed):
        super().__init__(rules,seed)
        reachable=flood(self.board,self.layout.key)
        safe=[p for p in reachable if self.layout.zones[p]>=2 and p not in self.protected
              and p not in self.layout.slots and self.layout.zones[p]!=self.layout.zones[self.layout.key]]
        if not safe:
            safe=[p for p in reachable if not self.home(p) and p not in self.protected and p not in self.layout.slots]
        backup=max(safe,key=lambda p:(reachable[p],manhattan(p,self.layout.exit),p))
        self.keys=[AccessKey(0,self.layout.key),AccessKey(1,backup)]
        self.protected.add(backup)
        self.requests={}
        self.witnessed=[[] for _ in self.positions]
        self.witnesses={}
        self.flagged=set()
        self.dialogue=KeyDialogue(len(self.positions))
        self.local=self.scan()
        self.initial=self.snapshot()

    def ground_keys(self):
        if not hasattr(self,"keys"):
            return super().ground_keys()
        return tuple(key.cell for key in self.keys if key.cell is not None)

    def held_key(self,i):
        return next((key for key in self.keys if key.carrier==i),None)

    def has_key(self,i):
        return self.held_key(i) is not None if hasattr(self,"keys") else super().has_key(i)

    def all_keys_held(self):
        return not self.ground_keys() if hasattr(self,"keys") else super().all_keys_held()

    def sync_primary(self):
        # A representative key stays available for historical spectator and Administrator fields.
        self.key=next(iter(self.ground_keys()),None)
        self.carrier=next((key.carrier for key in self.keys if key.carrier is not None),None)

    def view(self,i):
        v=super().view(i)
        if hasattr(self,"keys"):
            p=self.positions[i]
            sight=9 if self.capabilities[i]=="scout" else 6
            v["key_sight"]={d for d in v["tiles"] if self.vision(p,(p[0]+d[0],p[1]+d[1]),sight)}
            v["key_witnesses"]=[e["runner"] for e in self.witnessed[i] if self.tick-e["tick"]<=18]
        return v

    def discover(self,i,kind,cell):
        if kind!="key":
            return super().discover(i,kind,cell)
        if not hasattr(self,"keys"):
            return
        key=next((key for key in self.keys if key.cell==cell),None)
        if key is not None and ("key",key.id) not in self.discovered[i]:
            self.discovered[i].add(("key",key.id))
            self.discovered[i].add("key")
            self.event("key_discovered",runner=i,cell=cell,key_id=key.id)

    def may_take(self,key,i):
        if not self.active(i) or self.has_key(i):
            return False
        if key.previous!=i:
            return True
        # Another active inhabitant must get a chance before this one can reclaim it.
        return self.tick>=key.release and not any(j!=i and self.active(j) for j in range(len(self.positions)))

    def close_enough(self,a,b):
        p,q=self.positions[a],self.positions[b]
        return manhattan(p,q)<=1 and self.vision(p,q,1)

    def key_tools(self,i,near):
        if not hasattr(self,"keys"):
            return super().key_tools(i,near)
        if self.opened:
            return []
        held=self.held_key(i)
        if held is not None:
            options=[("drop",None)]
            options.extend(("offer",j) for j in near if self.may_take(held,j))
            pending=self.requests.get(i)
            if pending and pending.requester in near and self.may_take(held,pending.requester):
                options.extend((kind,pending.requester) for kind in ("handover_key","refuse_key"))
            return options
        options=[]
        for j in near:
            key=self.held_key(j)
            if key is None or not self.may_take(key,i):
                continue
            if key.offer and key.offer[0]==i and self.tick-key.offer[1]<=4:
                options.append(("accept",j))
            if j not in self.requests:
                options.append(("request_key",j))
        return options

    def transfer(self,key,receiver):
        holder=key.carrier
        if holder is None or not self.may_take(key,receiver) or not self.close_enough(holder,receiver):
            return
        key.carrier,key.received,key.offer=receiver,self.tick,None
        key.previous,key.release=holder,self.tick+self.rules.reclaim
        self.requests.pop(holder,None)
        self.sync_primary()
        self.event("key_transfer",runner=holder,receiver=receiver,key_id=key.id,cell=self.positions[receiver])

    def drop(self,i,cause):
        key=self.held_key(i)
        if key is None or self.opened:
            return
        key.cell,key.carrier,key.offer=self.positions[i],None,None
        key.previous,key.release=i,self.tick+self.rules.reclaim
        self.requests.pop(i,None)
        self.sync_primary()
        self.event("key_drop",runner=i,key_id=key.id,cell=key.cell,cause=cause)

    def drop_on_elimination(self,i):
        self.drop(i,"carrier eliminated")

    def interact(self,pickup=True):
        if not self.opened and pickup:
            for i,p in enumerate(self.positions):
                for key in self.keys:
                    if key.cell==p and self.may_take(key,i):
                        key.cell,key.carrier,key.received=None,i,self.tick
                        self.sync_primary()
                        self.event("key_acquired",runner=i,key_id=key.id,cell=p)
        if not self.opened and not self.rules.explicit_unlock:
            carrier=next((key.carrier for key in self.keys if key.carrier is not None
                          and self.active(key.carrier) and self.positions[key.carrier]==self.layout.exit),None)
            if carrier is not None:
                self.unlock(carrier)
        if self.opened:
            for i,p in enumerate(self.positions):
                if self.active(i) and p==self.layout.exit:
                    self.escaped[i]=True
                    self.event("escape",runner=i,cell=p)

    def unlock(self,i):
        self.requests.clear()
        key=self.held_key(i)
        self.opened=True
        self.event("exit_unlocked",runner=i,cell=self.positions[i],key_id=key.id)
        self.dialogue.notice(i,"EXIT_UNLOCKED",self.positions[i],self.tick)

    def witnesses_at(self,carrier,requester):
        return {i for i in range(len(self.positions)) if i!=carrier and self.active(i)
                and self.vision(self.positions[i],self.positions[carrier],3)
                and self.vision(self.positions[i],self.positions[requester],3)}

    def record_refusal(self,request,explicit):
        i,j=request.carrier,request.requester
        kind="key_refused" if explicit else "key_withheld"
        report="KEY_REFUSAL" if explicit else "KEY_WITHHELD"
        witnesses=self.witnesses_at(i,j) if explicit else request.witnesses
        self.requests.pop(i,None)
        self.event(kind,runner=i,requester=j,key_id=request.key.id,cell=self.positions[i],witnesses=sorted(witnesses))
        for witness in witnesses:
            notes=self.witnessed[witness]
            notes.append(dict(runner=i,tick=self.tick,cell=self.positions[i],report=report))
            del notes[:-8]
        support=self.witnesses.setdefault(i,set())
        support.update(witnesses)
        if len(support)>=self.rules.quorum and i not in self.flagged:
            self.flagged.add(i)
            self.event("key_flagged",runner=i,witnesses=sorted(support),cell=self.positions[i])
            if i==self.saboteur and not self.exposed:
                self.exposed=True
                self.event("exposure",runner=i,cause="witnessed key refusal")

    def expire_custody(self):
        if self.opened:
            return
        for i,req in list(self.requests.items()):
            j=req.requester
            if (req.key.carrier!=i or not self.active(i) or not self.active(j)
                or not self.may_take(req.key,j) or not self.close_enough(i,j)
                or self.climbing[i] or self.stagger[i]):
                self.requests.pop(i)
                continue
            req.witnesses.intersection_update(self.witnesses_at(i,j))
            if self.tick>=req.deadline:
                self.record_refusal(req,False)
        for key in self.keys:
            if key.carrier is not None and self.tick-key.received>=self.rules.custody:
                self.drop(key.carrier,"custody expired")

    def act(self,i,tool):
        kind,target=tool
        if kind=="request_key":
            key=self.held_key(target)
            if target not in self.requests and key and self.may_take(key,i) and self.close_enough(i,target):
                self.requests[target]=Handoff(key,i,target,self.tick+4,self.witnesses_at(target,i))
                self.event(kind,runner=i,receiver=target,key_id=key.id,cell=self.positions[i])
        elif kind in ("handover_key","refuse_key"):
            req=self.requests.get(i)
            if req and req.requester==target and self.may_take(req.key,target) and self.close_enough(i,target):
                if kind=="handover_key":
                    self.transfer(req.key,target)
                else:
                    self.record_refusal(req,True)
        elif kind=="offer":
            key=self.held_key(i)
            if key and self.may_take(key,target) and self.close_enough(i,target):
                key.offer=target,self.tick
                self.event("key_offer",runner=i,receiver=target,key_id=key.id,cell=self.positions[i])
        elif kind=="accept":
            key=self.held_key(target)
            if key and key.offer and key.offer[0]==i and self.tick-key.offer[1]<=4:
                self.transfer(key,i)
        else:
            super().act(i,tool)

    def stationary_tool(self,kind):
        return kind in KEY_TOOLS or super().stationary_tool(kind)

    def snapshot(self):
        state=super().snapshot()
        if hasattr(self,"keys"):
            state["access_keys"]=[dict(id=k.id,cell=k.cell,carrier=k.carrier) for k in self.keys]
        return state

    def results(self):
        row=super().results()
        row["key_refusals"]=sum(e["kind"] in ("key_refused","key_withheld") for e in self.events)
        row["key_flags"]=len(self.flagged)
        row["witnessed_exposure"]=any(e["kind"]=="exposure" and bool(e.get("cause")) for e in self.events)
        return row
