"""Reconstruct pre-elimination histories and normalize risk by exposure."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .v4_match import save
from .v4_world import manhattan
from .v53 import init_worker
from .v55 import actor_for
from .v55_match import Session55, rules_for, run
from .world import MOVES

ACTOR = None
STATIONARY = {"hold","climb","rest","sleep","wake","plant","tend","harvest","pack",
              "eat_store","eat_ration","give_food","unlock_exit","leave_maze"}


def classify(history, hit):
    last = history[-1]
    recent = history[-6:]
    turning = last["intent"] != last["from"] and last["intent"] != last["to"]
    if last["starved"] or last["exhausted"]:
        major = "resource immobilization in danger"
    elif last["stagger"]>0 or any(row["stagger"]>0 for row in recent[:-1]) and hit["tick"]<=recent[0]["tick"]+7:
        major = "repeat hit around stagger recovery"
    elif last["stationary"] or last["activity"] in ("rest","sleep"):
        major = "stationary action during danger"
    elif last["goal"]=="glade" and last["outside"]:
        major = "failed retreat to Glade"
    elif last["move"] and last["from"]==last["to"] and not last["blocked_by_status"]:
        major = "attempted move did not advance"
    elif hit["tick"]==last["tick"] and last["goal"]=="frontier" and last["from"]!=last["to"]:
        major = "movement contact while exploring"
    elif last["targeted"] or any(row["targeted"] for row in recent):
        major = "failed pursuit evasion"
    else:
        major = "creature contact without recent targeted pursuit"
    return major, dict(stagger=any(row["stagger"]>0 for row in recent),
                       pursuit=any(row["targeted"] for row in recent),
                       stationary=any(row["stationary"] for row in recent),
                       resources=any(row["starved"] or row["exhausted"] for row in recent),
                       attempted_return=any(row["goal"]=="glade" for row in recent),
                       missed_route=turning and any(r["move"] and r["from"]==r["to"] and
                                                    not r["blocked_by_status"] for r in recent))


class AuditSession(Session55):
    def __init__(self,rules,seed):
        super().__init__(rules,seed,"b0")
        self.history=[deque(maxlen=20) for _ in self.world.positions]
        self.deaths=[]
        self.exposure=Counter()
        self.pending=[]
        self.preparation=Counter()

    def actions(self,*args,**kwargs):
        w=self.world
        actions,entries=super().actions(*args,**kwargs)
        self.pending=[]
        at_risk={b.target for b in w.creatures if b.state in ("chase","detect")}
        for i,a in enumerate(actions):
            if not w.active(i):
                self.pending.append(None)
                continue
            tools=w.tools(i)
            kind=tools[a.tool][0]
            pos=w.positions[i]
            dy,dx=MOVES[a.move]
            mind=self.minds[i]
            self.preparation["pack_available"]+=any(k=="pack" for k,_ in tools)
            self.preparation["pack_selected"]+=kind=="pack"
            self.preparation["eat_ration_selected"]+=kind=="eat_ration"
            self.preparation["ration_carried_ticks"]+=bool(w.rations[i])
            immobile=w.activity[i]!="awake" or w.starved[i] or w.exhausted[i] or (w.stagger[i] and (w.stagger[i]-1)%2==0)
            self.pending.append(dict(tick=w.tick,night=w.night,**{"from":pos},
                                     goal=mind.last_goal.kind,intent=(pos[0]+dy,pos[1]+dx),
                                     route=len(mind.last_goal.route),move=a.move,boost=a.boost,
                                     visible=len(w.local[i]["threats"]),targeted=i in at_risk,
                                     hp=w.health[i],energy=round(w.energy[i],1),satiety=round(w.satiety[i],1),ration=w.rations[i],
                                     activity=w.activity[i],tool=kind,stationary=kind in STATIONARY,
                                     starved=w.starved[i],exhausted=w.exhausted[i],stagger=w.stagger[i],
                                     blocked_by_status=bool(immobile),outside_before=not w.home(pos)))
        return actions,entries

    def observe(self,actions,events):
        super().observe(actions,events)
        w=self.world
        hits={e["runner"]:e for e in events if e["kind"]=="hit"}
        for i,item in enumerate(self.pending):
            if item is None:
                continue
            q=w.positions[i]
            item.update(to=q,outside=not w.home(q),hit=i in hits,after=w.health[i])
            self.history[i].append(item)
            # Split a transition between its movement and chase phases. People who
            # die on that transition contributed exposure while still active.
            if item["outside_before"]:
                self.exposure["night" if item["night"] else "day"]+=.5
            if item["outside"]:
                self.exposure["night" if w.night else "day"]+=.5
        for e in events:
            if e["kind"]=="eliminated":
                i=e["runner"]
                past=list(self.history[i])
                cause,flags=classify(past,hits[i])
                self.deaths.append(dict(runner=i,tick=e["tick"],cause=cause,flags=flags,history=past,
                                        night=e["tick"]%w.rules.ticks>=w.rules.daylight))


def audit(seed):
    global ACTOR
    if ACTOR is None:
        ACTOR=actor_for()
    rules=rules_for("b0")
    s=AuditSession(rules,seed)
    row,_,_=run("b0",rules,seed,ACTOR,session=s)
    key=next((e["tick"] for e in s.world.events if e["kind"]=="key_acquired"),None)
    first=next((i for i,e in enumerate(s.world.events) if e["kind"]=="key_acquired"),len(s.world.events))
    early=sum(e["kind"]=="eliminated" for e in s.world.events[:first])
    return dict(seed=seed,wins=row["success"],key=row["key_delivery"],first_key=key,deaths=s.deaths,
                before_key=early,before_sunset=any(d["tick"]<rules.daylight for d in s.deaths),
                outside=dict(s.exposure),preparation=dict(s.preparation))


def summarize(rows):
    deaths=[death for row in rows for death in row["deaths"]]
    outside=sum((Counter(row["outside"]) for row in rows),Counter())
    prep=sum((Counter(row["preparation"]) for row in rows),Counter())
    night=sum(d["night"] for d in deaths)
    return dict(cases=len(rows),lost_any=sum(bool(row["deaths"]) for row in rows),
                lost_before_sunset=sum(row["before_sunset"] for row in rows),deaths=len(deaths),
                day_deaths=len(deaths)-night,night_deaths=night,before_key=sum(r["before_key"] for r in rows),
                before_key_timestamp=sum(r["first_key"] is None or d["tick"]<r["first_key"]
                                         for r in rows for d in r["deaths"]),
                outside=dict(outside),deaths_per_1000_outside={p:1000*n/max(1,outside[p]) for p,n in
                (("day",len(deaths)-night),("night",night))},
                causes=dict(Counter(d["cause"] for d in deaths)),preparation=dict(prep))


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=5_871_000)
    p.add_argument("--count",type=int,default=64)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers,initializer=init_worker) as pool:
        rows=list(pool.map(audit,range(a.seed,a.seed+a.count)))
    s=summarize(rows)
    save(a.out,dict(summary=s,rows=rows))
    print(s,flush=True)


if __name__=="__main__":
    main()
