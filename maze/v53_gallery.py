"""Record representative V5.3 episodes selected by recorded events on development seeds."""
import argparse
import json
from pathlib import Path

from .v4_match import save
from .v521 import TEAM
from .v52_agents import load52
from .v52_match import play,setup,verify52
from .v53 import init_worker
from .v53_admin import AdminController,load_admin


def publish(out,name,replay):
    verify52(json.loads(json.dumps(replay)))
    save(out/f"{name}.json",replay)
    print(name,replay["seed"],replay["outcome"]["escaped"],replay["outcome"]["survived"],flush=True)
    return dict(seed=replay["seed"],ticks=replay["outcome"]["ticks"],
                events={kind:[e["tick"] for e in replay["events"] if e["kind"]==kind][:8]
                        for kind in ("return_before_dusk","harvest","give_food","sleep","shift","pursuit_burst","team_escape")})


def record(args):
    runner=load52(args.runner)
    warden=load52(args.warden) if args.warden else None
    admin=load_admin(args.administrator) if args.administrator else None
    baseline=load52(TEAM)
    best={}
    def consider(key,score,replay):
        if key not in best or score>best[key][0]:
            best[key]=score,replay
    loyal_rules=setup(17,"strong-night",economy="balanced")
    predator_rules=setup(17,"predator-night",economy="balanced",predator="burst")
    hidden_rules=setup(17,"light","hidden",economy="balanced",access_keys=2)
    edit_rules=setup(17,"farming","hidden",economy="balanced",access_keys=2,training_modules=True)
    for seed in range(args.seed,args.seed+args.count):
        row,replay,_=play(loyal_rules,seed,"learned",record=True,model=runner,control_label=args.label)
        returns=[e["runner"] for e in replay["events"] if e["kind"]=="return_before_dusk" and e["tick"]<64]
        consider("loyal-survival",(row["survived"]>=3 and row["ticks"]>91,len(set(returns)),
                                 row["food_produced"]>0,row["escaped"]),replay)
        for close in (e for e in replay["events"] if e["kind"]=="gates_closed"):
            state=replay["frames"][close["tick"]-1]["state"]
            sheltered={e["runner"] for e in replay["events"] if e["kind"]=="return_before_dusk"
                       and 0<close["tick"]-e["tick"]<=14 and e["runner"] not in close["outside"]
                       and state["health"][e["runner"]]>0 and not state["escaped"][e["runner"]]}
            if len(sheltered)>1:
                consider("group-retreat",(len(sheltered),row["survived"],-close["tick"]),replay)
        if row["food_transfers"]:
            consider("food-assistance",(row["food_transfers"],row["recoveries"]),replay)
        protections=[e for e in replay["events"] if e["kind"]=="hold" and any(
            seen["kind"]=="detect" and seen["creature"]==e["creature"] and seen["runner"]!=e["runner"]
            and 0<=e["tick"]-seen["tick"]<=4 for seen in replay["events"])]
        if protections:
            consider("guardian-assistance",(len(protections),row["survived"]),replay)
        meals_from_harvest=max(0,row["food_consumed"]-loyal_rules.initial_food-row["box_food"])
        if meals_from_harvest and row["food_produced"]:
            consider("farm-and-meals",(meals_from_harvest,row["survived"],-row["food_wasted"]),replay)
        if not args.skip_predator:
            r,p,_=play(predator_rules,seed,"learned",record=True,model=runner,control_label=args.label)
            if r["night_pursuit_burst"]:
                consider("night-pursuit",(r["night_pursuit_burst"],r["night_evaded"],r["survived"]),p)
        if warden is not None:
            wr,w,_=play(hidden_rules,seed,"learned",warden="learned",model=runner,warden_model=warden,record=True,
                        control_label=args.label,warden_label="V5.3 PPO Warden · learned pilot")
            consider("warden-pilot",(wr["saboteur_win"],wr["survived"],-wr["escaped"],wr["non_exposure"]),w)
        if admin is not None:
            t=AdminController(admin)
            ar,a,_=play(edit_rules,seed,"learned",model=baseline,record=True,admin_decider=t,
                        admin_label="V5.3 Administrator · learned pilot",
                        control_label="V5.2.1 Loyal team · frozen for Administrator training")
            if ar["shift"]:
                direct=play(edit_rules,seed,"learned",model=baseline)[0]
                consider("administrator-edit",(direct["loyal_escaped"]-ar["loyal_escaped"],ar["shift"]),a)
    output={name:publish(args.out,name,replay) for name,(_,replay) in best.items()}
    if "loyal-survival" in best:
        same_seed=best["loyal-survival"][1]["seed"]
        _,replay,_=play(loyal_rules,same_seed,"learned",model=baseline,record=True,
                       control_label="V5.2.1 Loyal team · learned baseline")
        output["loyal-baseline"]=publish(args.out,"loyal-baseline",replay)
    if "administrator-edit" in best:
        same_seed=best["administrator-edit"][1]["seed"]
        _,replay,_=play(edit_rules,same_seed,"learned",model=baseline,record=True,
                       control_label="V5.2.1 Loyal team · frozen for Administrator training")
        output["administrator-static"]=publish(args.out,"administrator-static",replay)
    save(args.out.parent/"showcase.json",output)


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner",type=Path,default=TEAM)
    p.add_argument("--warden",type=Path)
    p.add_argument("--administrator",type=Path)
    p.add_argument("--seed",type=int,default=5_810_300)
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--label",default="V5.3 Loyal team · learned candidate")
    p.add_argument("--skip-predator",action="store_true")
    p.add_argument("--out",type=Path,default=Path("artifacts/v53/recordings"))
    record(p.parse_args())


if __name__=="__main__":
    main()
