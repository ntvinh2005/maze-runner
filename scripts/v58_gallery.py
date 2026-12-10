"""Publish real Arena recordings selected from measured V5.8 matches."""
import argparse
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v4_match import save
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v58 import ROOT, match
from maze.v58_learning import actor
from maze.v58_world import setup58


def read(name):
    return json.loads((ROOT/(name+".json")).read_text(encoding="utf-8"))["rows"]


def details(data):
    events=data["events"]
    considered=[]
    for frame_time,frame in enumerate(data["frames"],1):
        for i,row in enumerate(frame["strategy"]["runners"]):
            decision=row.get("value_experiment") if row else None
            if decision and decision["value"] is not None:
                other=decision["alternative"]
                if decision["action"]!="independent" or other and other["action"] in ("TASK_ACCEPT","continue"):
                    considered.append(dict(tick=frame_time,runner=i,**decision))
    return dict(proposals=[e for e in events if e.get("type")=="TASK_PROPOSAL" and e["kind"]=="speech"][:8],
                replies=[e for e in events if e.get("type") in ("TASK_ACCEPT","TASK_REJECT","TASK_CANCEL")
                         and e["kind"]=="speech"][:16],
                tasks=[e for e in events if e["kind"]=="task_complete"][:16],
                decisions=considered[:22],
                supplies=[e for e in events if e["kind"] in ("pack","give_food")][:16],
                reports=[e for e in events if e["kind"]=="speech" and e.get("relay")][:8],
                edits=[e for e in events if e["kind"]=="shift"][:8])


def publish(name,seed,runner,preset,admin="static",warden=None):
    hidden=warden is not None
    rules=setup58(preset,mode="hidden" if hidden else "specialized",access_keys=2 if hidden else 1)
    row,data=match(seed,rules,actor(),runner,admin,warden or "scripted",True)
    verified=json.loads(json.dumps(data))
    assert verify52(verified)
    save(ROOT/"recordings"/(name+".json"),data)
    print(name,seed,runner,admin,row["escaped"],row["survived"],row["rejections"],row["escorted"],flush=True)
    return dict(seed=seed,runner=runner,preset=preset,admin=admin,warden=warden,
                row={k:row[k] for k in ("ticks","success","survived","escaped","key_delivery","plans",
                                        "escorted","packed","food_transfers","rejections","cancellations",
                                        "all_alive","no_escape","non_exposure","saboteur_win","shift","reroutes")},
                evidence=details(verified))


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups",nargs="*")
    a=p.parse_args()
    if any(g not in ("runners","admin","warden","field") for g in a.groups):
        p.error("Choose runners, admin, warden, or field")
    index=ROOT/"gallery.json"
    gallery=json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    groups=a.groups or ("runners","admin","warden","field")
    if "runners" in groups:
        rows=read("runner-value")
        best=max(rows,key=lambda r:(r["success"],r["plans"]>0,r["escorted"],r["packed"],r["survived"],-r["ticks"]))
        seed,(_,_,runner,preset,admin,_)=best["seed"],best["job"]
        gallery["plan-value"]=publish("plan-value",seed,runner,preset,admin)
        gallery["same-expedition-c2"]=publish("same-expedition-c2",seed,"d0",preset,admin)
        focused=max(rows,key=lambda r:(r["rejections"],r["cancellations"],r["plans"],r["success"]))
        if focused["seed"]!=seed or focused["job"][3]!=preset:
            gallery["selective-cooperation"]=publish("selective-cooperation",focused["seed"],"d3",
                                                     focused["job"][3],focused["job"][4])
        control=[r for r in read("runner-controls") if r["job"][2]=="d2" and r["job"][3]=="farming"]
        supply=max(control,key=lambda r:(r["packed"]>1,r["escorted"],r["success"],r["plans"]))
        gallery["cooperative-expedition"]=publish("cooperative-expedition",supply["seed"],"d2","farming")
    if "field" in groups:
        for field,name in (("escorted","key-escort"),("food_transfers","ration-transfer")):
            matches=[r for r in read("runner-controls") if r[field]]
            if matches:
                chosen=max(matches,key=lambda r:(r[field],r["key_delivery"],r["escaped"]))
                _,seed,runner,preset,admin,_=chosen["job"]
                gallery[name]=publish(name,seed,runner,preset,admin)
        dynamic=ROOT/"dynamic-controls.json"
        if dynamic.exists():
            candidates=read("dynamic-controls")
            if (ROOT/"dynamic-value.json").is_file():
                candidates+=read("dynamic-value")
            candidates=[r for r in candidates if r["job"][2]!="d0" and r["cancellations"]]
            for row in sorted(candidates,key=lambda r:(r["job"][2]!="d3",-r["reroutes"],-r["cancellations"]))[:10]:
                seed=row["seed"]
                runner=row["job"][2]
                _,data=match(seed,setup58("light"),actor(),runner,"timed57",record=True)
                shifts=[e["tick"] for e in data["events"] if e["kind"]=="shift"]
                cancels=[e for e in data["events"] if e.get("type")=="TASK_CANCEL" and e["kind"]=="speech"]
                observed=next((e for e in cancels if any(0<=e["tick"]-t<=4 for t in shifts)),None)
                if observed:
                    report=publish("plan-cancelled-after-shift",seed,runner,"light","timed57")
                    gallery["plan-cancelled-after-shift"]=dict(report,cancellation=observed)
                    break
    if "admin" in groups:
        rows=read("admin-evaluation")
        grouped={}
        for r in rows:
            grouped.setdefault(r["seed"],{})[r["job"][4]]=r
        paired=[d for d in grouped.values() if "timed57" in d and "residual58" in d]
        chosen=max(paired,key=lambda d:(d["timed57"]["escaped"]-d["residual58"]["escaped"],
                                       d["residual58"]["reroutes"],d["residual58"]["shift"]))
        seed=chosen["timed57"]["seed"]
        for name in ("timed57","residual58"):
            file="administrator-timed" if name=="timed57" else "administrator-residual"
            gallery[file]=publish(file,seed,"d0",chosen[name]["job"][3],name)
    if "warden" in groups:
        rows=[r for r in read("warden-evaluation") if r["job"][-1]=="learned"]
        row=max(rows,key=lambda r:(r["saboteur_win"],r["success"],r["survived"],r["key_delivery"]))
        gallery["hidden-competition"]=publish("hidden-competition",row["seed"],"d0",row["job"][3],
                                               row["job"][4],"learned")
        gallery["three-faction-showcase"]=publish("three-faction-showcase",5806010,"d3","farming",
                                                "residual58","learned")
    save(index,gallery)


if __name__=="__main__":
    main()
