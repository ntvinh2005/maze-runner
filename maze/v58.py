"""Run the V5.8 matched strategic controls and versioned replays."""
import argparse
import json
from pathlib import Path
from functools import lru_cache

from .v4_match import ADMINS, save
from .v52_agents import load52
from .v52_match import verify52
from .v53 import init_worker
from .v55 import actor_for
from .v56 import Mind56
from .v56_navigation import Schedule
from .v57 import ADMIN_NAMES, Session57, load_macro, match as match57
from .v57_agents import BoundedScorer
from .v58_admin import controller
from .v58_agents import ValueMind, load_value
from .v58_world import make_world, setup58

ROOT=Path("artifacts/v58")
VALUE=ROOT/"plan-value.json"
RESIDUAL=ROOT/"admin-residual.json"
HISTORICAL_WARDEN=Path("artifacts/v53-training/warden/best.pt")
RUNNERS={
    "d0":"D0 · Frozen A0 with C2",
    "d1":"D1 · V5.7 learned macro",
    "d2":"D2 · V5.7 bounded macro",
    "d3":"D3 · V5.8 counterfactual plan value",
}
RESIDUAL_NAME="V5.8 residual over Timed · experimental"


@lru_cache(maxsize=2)
def plan_model(path=VALUE):
    return load_value(json.loads(path.read_text(encoding="utf-8")))


class Session58(Session57):
    def __init__(self,rules,seed,runner,record=False,model=None):
        scorer=load_macro() if rules.team_tasks and runner in ("d1","d2") else None
        if runner=="d2" and scorer is not None:
            scorer=BoundedScorer(scorer)
        super().__init__(rules,seed,scorer,record,make_world(rules,seed))
        if runner=="d3" and rules.team_tasks:
            schedule=Schedule.from_rules(rules)
            network=model if model is not None else plan_model()
            self.minds=[m if i==self.world.saboteur else ValueMind(schedule,network,record=record)
                        for i,m in enumerate(self.minds)]

    def observe(self,actions,events):
        super().observe(actions,events)
        if self.record:
            for row,mind in zip(self.frames[-1]["runners"],self.minds):
                if row is not None and isinstance(mind,ValueMind):
                    row["value_experiment"]=mind.decision


@lru_cache(maxsize=1)
def historical_warden():
    return load52(HISTORICAL_WARDEN)


def match(seed,rules,actor,runner="d3",admin="static",warden="scripted",record=False,
          model=None,warden_model=None,warden_label=None,admin_path=RESIDUAL,session=None,runner_label=None):
    s=session if session is not None else Session58(rules,seed,runner,record,model)
    if warden=="mimic" and s.world.saboteur is not None:
        s.minds[s.world.saboteur]=Mind56("c2",Schedule.from_rules(rules),"b2",record)
    if warden=="learned" and rules.mode=="hidden" and warden_model is None:
        warden_model=historical_warden()
        warden_label="V5.3 frozen Warden pilot · learned, unqualified"
    admin_log=[]
    residual=controller(admin_path,admin_log.append if record else None) if admin=="residual58" else None
    row,data=match57(seed,rules,actor,runner="control57",admin=admin if residual is None else "static",
                     warden=warden,warden_model=warden_model,warden_label=warden_label,
                     record=record,session=s,runner_label=runner_label or RUNNERS[runner],controller=residual,
                     admin_label=RESIDUAL_NAME if residual else None)
    events=s.world.events
    row.update(rejections=sum(e.get("type")=="TASK_REJECT" and e["kind"]=="speech" for e in events),
               cancellations=sum(e.get("type")=="TASK_CANCEL" and e["kind"]=="speech" for e in events),
               escorted=len({e["task_id"] for e in events if e.get("effect")=="supported_progress"}),
               relayed=sum(e.get("relay",False) for e in events if e["kind"]=="speech"))
    if data is not None:
        data["schema"]=58
        data["strategy"]["administrator"]=admin_log
        data["strategy"].update({k:row[k] for k in ("rejections","cancellations","escorted","relayed")})
    return row,data


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--size",type=int,default=17)
    p.add_argument("--budget",type=int,choices=(3,6,8),default=6)
    p.add_argument("--preset",default="farming")
    p.add_argument("--runner",choices=RUNNERS,default="d3")
    p.add_argument("--admin",choices=[*ADMINS,*ADMIN_NAMES,"residual58"],default="static")
    p.add_argument("--warden",choices=("mimic","passive","scripted","learned"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.admin=="residual58" and not RESIDUAL.exists():
        p.error("Train the residual checkpoint first")
    rules=setup58(args.preset,args.size,args.budget,mode="hidden" if args.warden else "specialized",
                  access_keys=2 if args.warden else 1)
    row,data=match(args.seed,rules,actor_for(),args.runner,args.admin,args.warden or "scripted",True)
    save(args.out,data)
    assert verify52(json.loads(args.out.read_text(encoding="utf-8")))
    print(row,flush=True)


if __name__=="__main__":
    main()
