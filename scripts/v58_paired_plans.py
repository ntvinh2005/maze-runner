"""Record isolated learned replies and exact independent alternatives."""
import json
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v4_match import digest, save
from maze.v52_match import verify52
from maze.v53 import init_worker
from maze.v56_navigation import Schedule
from maze.v57 import load_macro
from maze.v57_agents import BoundedScorer
from maze.v58 import ROOT, Session58, match, plan_model
from maze.v58_agents import ValueMind
from maze.v58_learning import actor
from maze.v58_world import setup58

CASES=(
    ("paired-rendezvous","plan-bank",5802055,49,"TASK_ACCEPT","independent",None),
    ("paired-key-escort","skill-bank",5804021,7,"TASK_ACCEPT","independent",None),
    ("paired-detour","plan-bank",5802015,19,"independent","continue","resource"),
)


class PairedSession(Session58):
    def __init__(self,rules,seed,case,model,propose,forced):
        super().__init__(rules,seed,"d0",True)
        schedule=Schedule.from_rules(rules)
        self.fallback=BoundedScorer(load_macro())
        self.minds=[ValueMind(schedule,fallback=self.fallback if propose is None else None,record=True)
                    for _ in self.minds]
        self.case=case
        self.model=model
        self.propose=propose
        self.forced=forced
        self.intervention=None

    def preview_options(self,i,*args,**kwargs):
        preview=deepcopy(self)
        Session58.actions(preview,*args,**kwargs)
        return preview.minds[i].options_now

    def actions(self,*args,**kwargs):
        tick=self.world.tick
        speaker=None
        if self.propose and tick==self.propose["tick"]:
            for mind in self.minds:
                mind.scorer=self.fallback
            i=self.propose["runner"]
            options=self.preview_options(i,*args,**kwargs)
            j=next(j for j,o in enumerate(options)
                   if o.choice.action=="TASK_PROPOSAL" and o.choice.task=="escort")
            speaker=self.minds[i]
            speaker.forced_index=j
        reply=None
        if tick==self.case["tick"]:
            assert digest(self.world.snapshot())==self.case["prefix"]
            reply=self.minds[self.case["runner"]]
            if self.forced:
                action,task=self.forced
                i=self.case["runner"]
                options=self.preview_options(i,*args,**kwargs)
                reply.forced_index=next(j for j,o in enumerate(options) if
                                        (o.choice.action,o.choice.task)==(action,task))
            else:
                reply.value_model=self.model
        result=super().actions(*args,**kwargs)
        if speaker is not None:
            speaker.forced_index=None
        if reply is not None:
            self.intervention=reply.decision
            reply.forced_index=None
            reply.value_model=None
        return result


def main():
    init_worker()
    model=plan_model()
    summary={}
    for name,bank,seed,tick,expected,forced,forced_task in CASES:
        rows=json.loads((ROOT/(bank+".json")).read_text(encoding="utf-8"))["rows"]
        row=next(r for r in rows if r["seed"]==seed)
        state=next(s for s in row["states"] if s["tick"]==tick)
        rules=setup58(row["preset"])
        proposal=None if bank=="plan-bank" else row["states"][0]
        pair={}
        for flag in (False,True):
            s=PairedSession(rules,seed,state,model,proposal,(forced,forced_task) if flag else None)
            label=("Controlled branch · forced "+forced) if flag else "Controlled branch · one D3 decision"
            result,data=match(seed,rules,actor(),"d2",record=True,session=s,runner_label=label)
            assert verify52(json.loads(json.dumps(data)))
            assert s.intervention is not None
            if not flag:
                assert s.intervention["action"]==expected,s.intervention
            key="control" if flag else ("accept" if expected=="TASK_ACCEPT" else "independent")
            filename=name+"-"+key
            save(ROOT/"recordings"/(filename+".json"),data)
            horizon=min(tick+64,len(data["frames"]))
            frame=data["frames"][horizon-1]["state"]
            pair[key]=dict(file=filename,decision=s.intervention,tick=horizon,
                           alive=sum(h>0 for h in frame["health"]),escaped=sum(frame["escaped"]),
                           key_delivery=frame["open"],final_escaped=result["escaped"],
                           final_survived=result["survived"],final_success=result["success"],
                           escort_evidence=next((e for e in data["events"]
                                                 if e.get("effect")=="supported_progress"),None))
            print(name,key,s.intervention,pair[key],flush=True)
        summary[name]=dict(seed=seed,at=tick+1,runner=state["runner"],proposal=bool(proposal),pair=pair)
    save(ROOT/"paired-gallery.json",summary)


if __name__=="__main__":
    main()
