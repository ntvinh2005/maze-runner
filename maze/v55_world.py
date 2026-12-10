"""Experimental evacuation and local, persistent exit information."""
from dataclasses import dataclass, replace

from .v4_world import Report
from .v5_social import FACTS, Proposal, TTL
from .v52_world import Dialogue52, Rules52, World52
from .v522_keys import KeyCouncilWorld, KeyDialogue

EXIT_REPORTS = ("EXIT_FOUND", "EXIT_UNLOCKED")
MAX_HOPS = 3


@dataclass(frozen=True)
class Rules55(Rules52):
    exit_communication: bool = True
    explicit_evacuation: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.explicit_evacuation and not self.explicit_unlock:
            raise ValueError("Explicit evacuation requires explicit unlocking")


class ExitDialogue:
    def __init__(self, n):
        super().__init__(n)
        self.landmarks = [{} for _ in range(n)]
        self.heard_by = {}

    def exit_known(self, i):
        return any(k in self.facts[i] or k in self.landmarks[i] for k in EXIT_REPORTS)

    def offers(self, w, i):
        base = super().offers(w,i)
        if not w.rules.communication or not w.active(i) or w.tick-self.last[i]<w.rules.speech_cooldown:
            return base
        now = w.tick
        options = [p for p in base if p.kind not in (*EXIT_REPORTS,"REQUEST_INFORMATION")]
        reports = {}
        for kind in EXIT_REPORTS:
            if kind in self.facts[i]:
                cell,seen = self.facts[i][kind]
                reports[kind] = Proposal(kind,cell,seen,origin=i)
            elif kind in self.landmarks[i]:
                item = self.landmarks[i][kind]
                if item["hops"]<MAX_HOPS:
                    reports[kind] = Proposal(kind,item["cell"],item["observed"],origin=item["origin"],
                                             relay=True,root=item["root"],hops=item["hops"]+1)
        proposals = list(reports.values())
        for e in reversed(self.memory[i]):
            if (e["type"]=="REQUEST_INFORMATION" and now-e["received"]<=TTL[e["type"]]
                    and e["runner"]!=i and reports):
                best = reports.get("EXIT_UNLOCKED") or reports["EXIT_FOUND"]
                proposals.append(replace(best,recipient=e["runner"],reply=e["id"]))
                break
        if not self.exit_known(i):
            proposals.append(Proposal("REQUEST_INFORMATION",w.positions[i],now))
        for p in proposals:
            if now-self.sent[i].get(p.key(),-100)<(12 if p.kind in FACTS else 9):
                continue
            options.append(p)
        return options

    def send(self,w,i,p):
        super().send(w,i,p)
        if p.kind not in EXIT_REPORTS:
            return
        tick,data,receivers = self.queue[-1]
        root = data["id"] if p.root is None else p.root
        data.update(root=root,hops=p.hops)
        w.events[-1].update(root=root,hops=p.hops)
        visited = self.heard_by.setdefault(root,{i})
        receivers = [j for j in receivers if j not in visited and p.kind not in self.facts[j]
                     and p.kind not in self.landmarks[j]]
        self.queue[-1]=(tick,data,receivers)

    def deliver(self,w):
        pending = {(i,k) for i,facts in enumerate(self.landmarks) for k in facts}
        unique = []
        for when,msg,receivers in self.queue:
            if w.tick>=when and msg["type"] in EXIT_REPORTS:
                receivers = [i for i in receivers if w.active(i) and (i,msg["type"]) not in pending]
                pending.update((i,msg["type"]) for i in receivers)
            unique.append((when,msg,receivers))
        self.queue=unique
        super().deliver(w)
        for i,events in enumerate(self.arrivals):
            for e in events:
                if e["type"] not in EXIT_REPORTS:
                    continue
                visited = self.heard_by[e["root"]]
                visited.add(i)
                previous = self.landmarks[i].get(e["type"])
                if previous is None or e["hops"]<previous["hops"]:
                    self.landmarks[i][e["type"]] = e

    def navigation_reports(self,i,pos):
        reports = super().navigation_reports(i,pos)
        reports.extend(Report(e["runner"],"exit",e["cell"],e["observed"]) for e in self.incoming(i,pos)
                       if e["type"]=="EXIT_UNLOCKED" and e["cell"] is not None)
        return reports

    def phrase(self,w,i,p,ident):
        if p.relay and p.kind in EXIT_REPORTS:
            return ("I heard the exit is open." if p.kind=="EXIT_UNLOCKED" else "I heard where the exit is.")
        return super().phrase(w,i,p,ident)


class LocalDialogue(ExitDialogue, Dialogue52):
    pass


class LocalKeyDialogue(ExitDialogue, KeyDialogue):
    pass


class EvacuationRules:
    def __init__(self,rules,seed):
        super().__init__(rules,seed)
        if rules.exit_communication:
            old = self.dialogue
            self.dialogue = (LocalKeyDialogue if rules.access_keys==2 else LocalDialogue)(rules.population)
            self.dialogue.facts = old.facts
            self.local = self.scan()

    def scan(self):
        views=super().scan()
        if self.opened and isinstance(self.dialogue,ExitDialogue):
            for i,view in enumerate(views):
                if view and any(kind=="exit" for _,kind in view["tiles"].values()):
                    self.dialogue.notice(i,"EXIT_UNLOCKED",self.layout.exit,self.tick)
        return views

    def arrive_at_exit(self,i):
        if not self.rules.explicit_evacuation:
            super().arrive_at_exit(i)

    def tools(self,i):
        tools = super().tools(i)
        if (self.rules.explicit_evacuation and self.opened and self.active(i)
                and self.climbing[i] is None and self.positions[i]==self.layout.exit):
            tools.append(("leave_maze",None))
        return tools

    def act(self,i,tool):
        if tool[0]=="leave_maze":
            if self.active(i) and self.opened and self.positions[i]==self.layout.exit:
                super().arrive_at_exit(i)
        else:
            super().act(i,tool)

    def stationary_tool(self,kind):
        return kind=="leave_maze" or super().stationary_tool(kind)


class World55(EvacuationRules, World52):
    pass


class KeyWorld55(EvacuationRules, KeyCouncilWorld):
    pass


def make_world(rules,seed):
    return (KeyWorld55 if rules.access_keys==2 else World55)(rules,seed)
