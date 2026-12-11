"""Play matched V5.8.1 skill arms and reconstruct existing recordings."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

from .v4_match import ADMINS, save
from .v52_match import verify52
from .v53 import init_worker
from .v55 import actor_for
from .v56_navigation import Schedule
from .v57 import ADMIN_NAMES
from .v58 import Session58, match as match58
from .v581_agents import ARMS, SkillMind, model_from
from .v581_world import make_world, setup581

ROOT=Path("artifacts/v581")
REFERENCE={"e0":"d0","e1":"d2","e2":"d3"}
LABELS={"e0":"E0 · Frozen A0 with C2","e1":"E1 · Frozen D2","e2":"E2 · Original D3",
        "e3":"E3 · Personal preparation","e4":"E4 · Mission-aware escort",
        "e5":"E5 · Ration assistance","e6":"E6 · Strategic skill library","e7":"E7 · Iterated skill library"}


@lru_cache(maxsize=16)
def checkpoint(arm):
    return model_from(json.loads((ROOT/(arm+".json")).read_text(encoding="utf-8")))


class Session581(Session58):
    def __init__(self,rules,seed,arm,record=False,model=None,training=False):
        self.arm=arm
        self.first_sunset=None
        self.at_unlock=None
        self.active_ticks=0
        self.hunger_blocks=0
        self.energy_blocks=0
        old=REFERENCE.get(arm)
        super().__init__(rules,seed,old or "d0",record)
        if rules.mission_contracts:
            self.world=make_world(rules,seed)
        if old is None and rules.team_tasks:
            network=model if model is not None else None if training else checkpoint(arm)
            schedule=Schedule.from_rules(rules)
            self.minds=[m if i==self.world.saboteur else SkillMind(schedule,ARMS[arm],network,record=record)
                        for i,m in enumerate(self.minds)]

    def actions(self,*args,**kwargs):
        w=self.world
        live=[i for i in range(w.rules.population) if w.active(i)]
        self.active_ticks+=len(live)
        self.hunger_blocks+=sum(bool(w.starved[i]) for i in live)
        self.energy_blocks+=sum(bool(w.exhausted[i]) for i in live)
        return super().actions(*args,**kwargs)

    def observe(self,actions,events):
        super().observe(actions,events)
        if self.first_sunset is None and any(e["kind"]=="gates_closed" for e in events):
            self.first_sunset=sum(h>0 for h in self.world.health)
        if self.at_unlock is None and any(e["kind"]=="exit_unlocked" for e in events):
            self.at_unlock=sum(h>0 for h in self.world.health)


def setup_arm(arm,preset,**kwargs):
    from dataclasses import replace
    rules=setup581(preset,**kwargs)
    return replace(rules,mission_contracts=arm in ("e4","e6","e7"))


def match(seed,rules,actor,arm="e6",admin="static",warden="scripted",record=False,model=None,session=None,
          label=None):
    session=session if session is not None else Session581(rules,seed,arm,record,model)
    row,data=match58(seed,rules,actor,runner=REFERENCE.get(arm,"d0"),admin=admin,warden=warden,
                     record=record,session=session,runner_label=label or LABELS[arm])
    w=session.world
    events=w.events
    recipients=set()
    recovered=set()
    for e in events:
        if e["kind"]=="give_food":
            recipients.add(e["receiver"])
        elif e["kind"]=="recovered" and e["runner"] in recipients:
            recovered.add(e["runner"])
    donors={e["runner"] for e in events if e["kind"]=="give_food"}
    details=dict(active_ticks=session.active_ticks,hunger_blocks=session.hunger_blocks,
                 energy_blocks=session.energy_blocks,alive_at_sunset=session.first_sunset,
                 alive_at_unlock=session.at_unlock,
                 escort_proposed=sum(e["kind"]=="speech" and e.get("type")=="TASK_PROPOSAL" and
                                     e.get("task")=="escort" for e in events),
                 escort_accepted=sum(e["kind"]=="speech" and e.get("type")=="TASK_ACCEPT" and
                                     e.get("task")=="escort" for e in events),
                 escort_steps=sum(e["kind"]=="escort_step" for e in events),
                 mission_escorts=len({e["task_id"] for e in events if e.get("effect")=="mission_escort"}),
                 food_requests=sum(e["kind"]=="speech" and e.get("type")=="TASK_PROPOSAL" and
                                   e.get("task")=="food" for e in events),
                 food_consumed_carried=sum(e["kind"]=="eat" and e.get("source")=="eat_ration" for e in events),
                 food_recoveries=len(recovered),providers_survived=sum(w.health[i]>0 for i in donors),
                 food_wasted=w.metrics["food_wasted"])
    row.update(details)
    if data:
        data["schema"]=581
        data["strategy"]["skills"]=details
    return row,data


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--preset",default="farming")
    p.add_argument("--arm",choices=LABELS,default="e6")
    p.add_argument("--admin",choices=[*ADMINS,*ADMIN_NAMES,"residual58"],default="static")
    p.add_argument("--warden",choices=("mimic","passive","scripted","learned"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rules=setup_arm(args.arm,args.preset,mode="hidden" if args.warden else "specialized",
                    access_keys=2 if args.warden else 1)
    row,data=match(args.seed,rules,actor_for(),args.arm,args.admin,args.warden or "scripted",True)
    save(args.out,data)
    assert verify52(json.loads(args.out.read_text(encoding="utf-8")))
    print(row,flush=True)


if __name__=="__main__":
    main()
