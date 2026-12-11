"""Publish verified independent, skill, and controlled handoff recordings."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v4_match import save
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v5_world import Action
from maze.v58_learning import actor
from maze.v581 import ROOT, Session581, match, setup_arm
from maze.v581_bank import food_source, new_session, walk


class PrefixSession(Session581):
    """Replay a labeled fixture prefix and give control back at a known tick."""
    def __init__(self,rules,seed,arm,prefix,script_meal=None):
        super().__init__(rules,seed,arm,record=True)
        self.prefix=prefix
        self.script_meal=script_meal

    def actions(self,*args,**kwargs):
        w=self.world
        if w.tick<len(self.prefix):
            record=self.prefix[w.tick]
            assert record["edit"] is None
            live=[i for i in range(w.rules.population) if w.active(i)]
            self.transitions+=len(live)
            self.active_ticks+=len(live)
            self.hunger_blocks+=sum(bool(w.starved[i]) for i in live)
            self.energy_blocks+=sum(bool(w.exhausted[i]) for i in live)
            return [Action(**r) for r in record["actions"]],[]
        actions,entries=super().actions(*args,**kwargs)
        if w.tick==len(self.prefix) and self.script_meal is not None:
            i=self.script_meal
            tools=w.tools(i)
            actions[i]=replace(actions[i],move=0,boost=0,tool=tools.index(("eat_ration",None)))
        return actions,entries


def events_of(data):
    events=data["events"]
    answer={}
    for kind in ("pack","give_food","eat","recovered","escort_step","task_complete","shift",
                 "exit_unlocked","return_before_dusk","escape","team_escape","speech"):
        selected=[e for e in events if e["kind"]==kind]
        if kind=="eat":
            selected=[e for e in selected if e.get("source")=="eat_ration"]
        if kind=="speech":
            selected=[e for e in selected if e.get("type") in ("TASK_PROPOSAL","TASK_ACCEPT","TASK_REJECT","TASK_CANCEL")]
        answer[kind]=selected[:20]
    return answer


def publish(name,row,data):
    assert verify52(json.loads(json.dumps(data)))
    save(ROOT/"recordings"/(name+".json"),data)
    report=dict(seed=data["seed"],policy=data["policies"],outcome=data["outcome"],skills=data["strategy"]["skills"],
                highlights=events_of(data),factions=data.get("spectator"))
    print(name,data["seed"],row["escaped"],row["survived"],row["packed"],
          row["food_transfers"],row["food_recoveries"],row["mission_escorts"],flush=True)
    return report


def fixture(seed):
    return dict(seed=seed,split="showcase",preset="farming",skill="food",batch=0,
                continuation="independent",terminal=False,admin="static",
                fixture="controlled_food",recipe="relay",prefix_only=True)


def controlled_food(index):
    for seed in range(5914000,5914016):
        job=fixture(seed)
        source=new_session(job)
        states=food_source(source,job)
        ready=next((r for r in states if any(c[0]=="eat_ration" for c in r["candidates"])),None)
        if ready is None:
            continue
        rules=source.world.rules
        start=next((r for r in states if any(c[0]=="TASK_ACCEPT" for c in r["candidates"])),None)
        if start and (ROOT/"e5.json").exists():
            session=PrefixSession(rules,seed,"e5",start["recorded_prefix"])
            row,data=match(seed,rules,actor(),"e5",record=True,session=session,
                           label="Controlled need and request · learned E5 after the request")
            if row["food_transfers"]:
                index["learned-food-response"]=publish("learned-food-response",row,data)
        arm="e5" if (ROOT/"e5.json").exists() else "e0"
        session=PrefixSession(rules,seed,arm,ready["recorded_prefix"])
        row,data=match(seed,rules,actor(),arm,record=True,session=session,
                       label="Controlled request and transfer · learned or frozen recovery")
        if not row["food_recoveries"]:
            session=PrefixSession(rules,seed,"e0",ready["recorded_prefix"],script_meal=ready["runner"])
            row,data=match(seed,rules,actor(),"e0",record=True,session=session,
                           label="Controlled physical handoff and meal · frozen C2 continuation")
        if row["food_recoveries"]:
            report=publish("food-recovery",row,data)
            report["fixture_actor"]=ready["runner"]
            report["fixture_tick"]=ready["tick"]
            recovering=[e["tick"] for e in data["events"] if e["kind"]=="recovered" and e["runner"]==ready["runner"]]
            motions=[i for i,f in enumerate(data["frames"]) if recovering and i>=recovering[0] and
                     f["state"]["positions"][ready["runner"]]!=data["frames"][i-1]["state"]["positions"][ready["runner"]]]
            report["resumed_movement_at"]=motions[0]+1 if motions else None
            index["food-recovery"]=report
            break


class PreparationSession(Session581):
    def __init__(self,rules,seed):
        super().__init__(rules,seed,"e0",record=True)
        self.runner=min(range(rules.population),key=lambda i:sum(
            abs(a-b) for a,b in zip(self.world.positions[i],self.world.store)))
        self.packed=False

    def actions(self,*args,**kwargs):
        actions,entries=super().actions(*args,**kwargs)
        w=self.world
        i=self.runner
        if not w.active(i):
            return actions,entries
        menu=w.tools(i)
        if not self.packed and w.tick<5:
            if ("pack",None) in menu:
                actions[i]=Action(tool=menu.index(("pack",None)))
                self.packed=True
            else:
                actions[i]=walk(w,i,w.store)
        elif (not w.home(w.positions[i]) and w.satiety[i]<32 and
                ("eat_ration",None) in menu and not w.local[i]["threats"]):
            actions[i]=Action(tool=menu.index(("eat_ration",None)))
        elif menu[actions[i].tool][0]=="eat_ration":
            actions[i]=replace(actions[i],tool=0)
        return actions,entries


class EscortSession(Session581):
    def __init__(self,rules,seed):
        super().__init__(rules,seed,"e4",record=True,training=True)
        self.parties=None
        self.accepted=False

    def actions(self,*args,**kwargs):
        w=self.world
        if self.parties is None:
            for i in range(w.rules.population):
                if not w.active(i) or not w.has_key(i):
                    continue
                choices=w.dialogue.offers(w,i)
                option=next(((j,m) for j,m in enumerate(choices) if m.kind=="TASK_PROPOSAL" and
                             m.task=="escort"),None)
                if option:
                    j,message=option
                    self.parties=(i,message.recipient)
                    actions,entries=super().actions(*args,**kwargs)
                    actions[i]=Action(speak=j)
                    return actions,entries
        if self.parties and not self.accepted:
            i,helper=self.parties
            choices=w.dialogue.offers(w,helper)
            reply=next((j for j,m in enumerate(choices) if m.kind=="TASK_ACCEPT" and m.task=="escort"
                        and m.recipient==i),None)
            if reply is not None:
                self.accepted=True
                self.minds[helper].skill_reference=True
                actions,entries=super().actions(*args,**kwargs)
                actions[helper]=Action(speak=reply)
                return actions,entries
        return super().actions(*args,**kwargs)


def controlled_escort(index):
    for seed in range(5919001,5919008):
        rules=setup_arm("e4","farming")
        session=EscortSession(rules,seed)
        row,data=match(seed,rules,actor(),"e4",record=True,session=session,
                       label="Controlled escort request and acceptance · C2 follows the actual carrier")
        if row["mission_escorts"]:
            index["mission-escort-fixture"]=publish("mission-escort-fixture",row,data)
            return
    if row["escort_steps"]:
        index["mission-escort-progress"]=publish("mission-escort-progress",row,data)


def controlled_preparation(index):
    for seed in range(5918001,5918005):
        rules=setup_arm("e0","light",initial_satiety=46.)
        session=PreparationSession(rules,seed)
        row,data=match(seed,rules,actor(),"e0",record=True,session=session,
                       label="Controlled personal pack and meal · frozen C2 expedition")
        if row["packed"] and row["food_consumed_carried"]:
            index["personal-preparation-fixture"]=publish("personal-preparation-fixture",row,data)
            break


def chosen_games(index):
    file=ROOT/"heldout-skills.json"
    if not file.exists():
        return
    rows=json.loads(file.read_text(encoding="utf-8"))["rows"]
    paired=ROOT/"final-paired.json"
    if paired.exists():
        rows+=json.loads(paired.read_text(encoding="utf-8"))["rows"]
    for arm,field,name in (("e3","packed","personal-preparation"),("e4","escort_steps","key-mission"),
                           ("e6","success","integrated-skill-run")):
        eligible=[r for r in rows if r["job"][2]==arm and r[field]]
        if not eligible:
            continue
        aim=max(eligible,key=lambda r:(r["food_consumed_carried"] if field=="packed" else r[field],
                                      r["success"],r["escaped"],-r["ticks"]))
        seed,preset,_,admin=aim["job"]
        for variant in (arm,"e0","e1") if arm=="e6" else (arm,):
            rules=setup_arm(variant,preset)
            row,data=match(seed,rules,actor(),variant,admin,record=True)
            key=name if variant==arm else name+"-"+variant
            index[key]=publish(key,row,data)
    if "personal-preparation" not in index:
        options=[r for r in rows if r["job"][2]=="e3" and r["key_delivery"]]
        for entry in sorted(options,key=lambda r:(-r["survived"],r["job"][1]))[:5]:
            seed,preset,_,admin=entry["job"]
            row,data=match(seed,setup_arm("e3",preset),actor(),"e3",admin,record=True)
            learned=[]
            for i,frame in enumerate(data["frames"],1):
                for j,runner in enumerate(frame["strategy"]["runners"]):
                    plan=runner.get("value_experiment") if runner else None
                    if plan and plan["action"]=="eat_store" and any(
                            e["kind"]=="eat" and e["tick"]==i-1 and e["runner"]==j and
                            e["source"]=="eat_store" for e in data["events"]):
                        learned.append(dict(tick=i,runner=j))
            if learned:
                report=publish("independent-pantry-meal",row,data)
                index["independent-pantry-meal"]=dict(report,meal=learned[0])
                break
        controlled_preparation(index)
    historical=ROOT/"heldout-controls.json"
    if historical.exists():
        rows=json.loads(historical.read_text(encoding="utf-8"))["rows"]
        options=[r for r in rows if r["job"][2]=="e1" and r["rejections"]]
        if options:
            seed,preset,_,admin=max(options,key=lambda r:r["rejections"])["job"]
            row,data=match(seed,setup_arm("e1",preset),actor(),"e1",admin,record=True)
            index["declining-a-plan"]=publish("declining-a-plan",row,data)
    if (ROOT/"e6.json").exists():
        for seed in range(5922001,5922005):
            row,data=match(seed,setup_arm("e6","light"),actor(),"e6","timed57",record=True)
            if row["reroutes"] or seed==5922004:
                index["timed-opponent"]=publish("timed-opponent",row,data)
                break
        seed=5922012
        settings=setup_arm("e6","farming",mode="hidden",access_keys=2)
        row,data=match(seed,settings,actor(),"e6","geometry57","learned",True)
        index["three-faction-exhibition"]=publish("three-faction-exhibition",row,data)


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--food-only",action="store_true")
    p.add_argument("--preparation-only",action="store_true")
    p.add_argument("--escort-only",action="store_true")
    args=p.parse_args()
    path=ROOT/"gallery.json"
    index=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if args.preparation_only:
        controlled_preparation(index)
    elif args.escort_only:
        controlled_escort(index)
    else:
        if args.food_only or "food-recovery" not in index:
            controlled_food(index)
        if not args.food_only:
            chosen_games(index)
    save(path,index)


if __name__=="__main__":
    main()
