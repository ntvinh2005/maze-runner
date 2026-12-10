"""Closed-world dialogue. Policy actions select from engine-validated proposals."""
from dataclasses import dataclass
from collections import deque

from .v4_layout import neighbors
from .v4_world import Report

PHRASES = {
    "KEY_FOUND": ("I found the access key.", "The key is here."),
    "KEY_ACQUIRED": ("I have the key.", "I've picked up the access key."),
    "EXIT_FOUND": ("I found a door.", "There's an exit over here."),
    "EXIT_UNLOCKED": ("The exit is open.", "The door has been unlocked."),
    "THREAT_REPORT": ("I saw a creature nearby.", "Careful. I spotted a creature."),
    "DANGER_SUSPECTED": ("I think something's nearby.", "I might have sensed movement."),
    "ROUTE_BLOCKED": ("This passage is blocked.", "I can't get through here."),
    "CURRENT_GOAL": ("I'm heading this way.", "This is where I'm going."),
    "REQUEST_INFORMATION": ("Has anyone found the exit?", "Does anyone know where the door is?"),
    "REQUEST_HELP": ("Can someone come help?", "I need help over here."),
    "OFFER_HELP": ("I can come help.", "I can come to you."),
    "ACKNOWLEDGE": ("Got it.", "I heard you."),
    "WAIT_FOR_ME": ("Wait for me!", "I'm still behind."),
    "FOLLOW_REQUEST": ("Can you follow me?", "Come this way with me?"),
    "RETREAT_SUGGESTION": ("We could head back to the Glade.", "Should we return to shelter?"),
    "MEET_AT_GLADE": ("Let's meet in the Glade.", "Meet me back at shelter."),
}
KINDS = ("NO_MESSAGE", *PHRASES)
TTL = {"KEY_FOUND":50, "KEY_ACQUIRED":8, "EXIT_FOUND":75, "EXIT_UNLOCKED":30,
       "THREAT_REPORT":7, "DANGER_SUSPECTED":5, "ROUTE_BLOCKED":12, "CURRENT_GOAL":12,
       "REQUEST_INFORMATION":15, "REQUEST_HELP":12, "OFFER_HELP":12, "ACKNOWLEDGE":8,
       "WAIT_FOR_ME":10, "FOLLOW_REQUEST":10, "RETREAT_SUGGESTION":12, "MEET_AT_GLADE":15}
FACTS = {"KEY_FOUND","KEY_ACQUIRED","EXIT_FOUND","EXIT_UNLOCKED","THREAT_REPORT","DANGER_SUSPECTED","ROUTE_BLOCKED"}
REPORTS = {"KEY_FOUND":"key","EXIT_FOUND":"exit","THREAT_REPORT":"threat","CURRENT_GOAL":"intent",
           "RETREAT_SUGGESTION":"retreat","MEET_AT_GLADE":"retreat","REQUEST_HELP":"help"}


@dataclass(frozen=True)
class Proposal:
    kind: str
    cell: tuple | None = None
    observed: int | None = None
    recipient: int | None = None
    reply: int | None = None
    origin: int | None = None
    relay: bool = False
    subject: int | None = None
    root: int | None = None
    hops: int = 0
    task: str | None = None

    def key(self):
        key=self.kind,self.cell,self.recipient,self.reply,self.subject
        return key+(self.task,self.root) if self.task else key


class Dialogue:
    def __init__(self,n):
        self.arrivals = [[] for _ in range(n)]
        self.memory = [deque(maxlen=24) for _ in range(n)]
        self.facts = [dict() for _ in range(n)]
        self.sent = [dict() for _ in range(n)]
        self.last = [-100]*n
        self.queue = []
        self.counter = 0

    def notice(self,i,kind,cell,tick):
        self.facts[i][kind] = (cell,tick)

    def offers(self,world,i):
        now = world.tick
        pos = world.positions[i]
        options = [Proposal("NO_MESSAGE")]
        if (not world.rules.communication or not world.active(i) or
                now-self.last[i]<world.rules.speech_cooldown):
            return options
        inbox = [e for e in self.memory[i] if now-e["sent"]<=TTL[e["type"]]]
        direct = {}
        for kind,(cell,tick) in sorted(self.facts[i].items()):
            if now-tick<=TTL[kind] and (kind!="KEY_FOUND" or world.key is not None) and (
                    kind!="KEY_ACQUIRED" or world.has_key(i)):
                direct[kind] = Proposal(kind,cell,tick,origin=i)
        options.extend(direct.values())
        for e in reversed(inbox):
            kind = e["type"]
            if kind in ("EXIT_FOUND","KEY_FOUND","THREAT_REPORT") and not e["relay"] and (
                kind not in direct and now-e["observed"]<=TTL[kind] and
                (kind!="KEY_FOUND" or world.key is not None)):
                options.append(Proposal(kind,e["cell"],e["observed"],origin=e["origin"],relay=True))
                direct[kind] = options[-1]
        for e in reversed(inbox):
            if e["type"]=="REQUEST_INFORMATION" and "EXIT_FOUND" in direct:
                f = direct["EXIT_FOUND"]
                options.append(Proposal(f.kind,f.cell,f.observed,e["runner"],e["id"],f.origin,f.relay))
                break
        for e in self.arrivals[i][-3:]:
            if e["type"] in FACTS or e["type"] in ("OFFER_HELP","FOLLOW_REQUEST"):
                options.append(Proposal("ACKNOWLEDGE",recipient=e["runner"],reply=e["id"]))
            if e["type"]=="REQUEST_HELP":
                options.append(Proposal("OFFER_HELP",pos,now,e["runner"],e["id"]))
        if "EXIT_FOUND" not in direct and not world.opened:
            options.append(Proposal("REQUEST_INFORMATION",pos,now))
        if world.warning[i] or world.health[i]<world.max_health[i] or "THREAT_REPORT" in direct:
            options.append(Proposal("REQUEST_HELP",pos,now))
        if world.rules.intents:
            goal = world.intentions[i]
            if goal is not None:
                options.append(Proposal("CURRENT_GOAL",goal,now))
            options.extend(Proposal(t,pos,now) for t in ("WAIT_FOR_ME","FOLLOW_REQUEST"))
            if world.night or world.rules.daylight-world.phase<=12:
                options.extend(Proposal(t,pos,now) for t in ("RETREAT_SUGGESTION","MEET_AT_GLADE"))
        return options[:1]+[p for p in options[1:] if now-self.sent[i].get(p.key(),-100)>=
                            (12 if p.kind in FACTS else 9)][:19]

    def send(self,world,i,p):
        if p.kind=="NO_MESSAGE":
            return
        now = world.tick
        self.counter += 1
        ident = self.counter
        origin = i if p.origin is None else p.origin
        seen = now if p.observed is None else p.observed
        self.last[i] = now
        self.sent[i] = {k:v for k,v in self.sent[i].items() if now-v<=20}
        self.sent[i][p.key()] = now
        text = self.phrase(world,i,p,ident)
        data = dict(id=ident,runner=i,type=p.kind,cell=p.cell,origin=origin,observed=seen,
                    sent=now,recipient=p.recipient,reply=p.reply,relay=p.relay,text=text,
                    confidence="uncertain" if p.kind=="DANGER_SUSPECTED" else "relayed" if p.relay else
                    "observed" if p.kind in FACTS else "intent")
        if p.subject is not None:
            data["subject"]=p.subject
        world.event("speech",**data)
        possible = self.reach(world,world.positions[i],world.rules.speech_range)
        receivers = [j for j,pos in enumerate(world.positions) if j!=i and world.active(j) and pos in possible
                     and (p.recipient is None or p.recipient==j)]
        self.queue.append((now+world.rules.delivery_delay,data,receivers))

    def phrase(self,world,i,p,ident):
        if p.relay:
            return {"EXIT_FOUND":"I heard there's a door nearby.",
                    "KEY_FOUND":"I heard where the key was.", "THREAT_REPORT":"Someone reported a creature."}[p.kind]
        return PHRASES[p.kind][(world.seed+ident*13+i)%2]

    @staticmethod
    def reach(world,start,limit):
        seen = {start}
        edge = {start}
        for _ in range(limit):
            edge = {q for p in edge for q in neighbors(p) if q not in seen and world.edge(p,q)}
            seen.update(edge)
        return seen

    def deliver(self,world):
        now = world.tick
        self.arrivals = [[] for _ in world.positions]
        later = []
        for tick,msg,receivers in self.queue:
            if now<tick:
                later.append((tick,msg,receivers))
                continue
            for j in receivers:
                if world.active(j):
                    evidence = dict(msg,received=now)
                    self.arrivals[j].append(evidence)
                    self.memory[j].append(evidence)
                    world.event("speech_delivered",id=msg["id"],runner=msg["runner"],receiver=j,
                                type=msg["type"],sent=msg["sent"])
        self.queue = later

    def incoming(self,i,pos):
        return [dict(e,cell=None if e["cell"] is None else (e["cell"][0]-pos[0],e["cell"][1]-pos[1]))
                for e in self.arrivals[i]]

    def navigation_reports(self,i,pos):
        return [Report(e["runner"],REPORTS[e["type"]],e["cell"],e["observed"])
                for e in self.incoming(i,pos) if e["cell"] is not None and e["type"] in REPORTS]
