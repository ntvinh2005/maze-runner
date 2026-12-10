"""Paired local-speech intervention on genuine mixed-knowledge evacuation states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

from .v4_match import save
from .v52_match import verify52
from .v53 import init_worker
from .v55_bank import fingerprint, load_bank, reference, resume_state, source_items
from .v55_match import Session55, rules_for, run
from .v55_world import EXIT_REPORTS


def guidance_actions(session,actions,enabled):
    w=session.world
    altered=[]
    for i,action in enumerate(actions):
        if not w.active(i):
            altered.append(action)
            continue
        offers=w.dialogue.offers(w,i)
        if not enabled:
            speak=0 if offers[action.speak].kind in (*EXIT_REPORTS,"REQUEST_INFORMATION") else action.speak
        else:
            nearby=any(abs(p[0])+abs(p[1])<=w.rules.speech_range for _,p,_ in w.local[i]["team"])
            choices=[(0,j) for j,p in enumerate(offers) if p.reply is not None and p.kind in EXIT_REPORTS]
            if not choices and nearby:
                choices=[(1 if p.kind=="REQUEST_INFORMATION" else 2 if p.relay else 3,j)
                         for j,p in enumerate(offers) if p.kind in (*EXIT_REPORTS,"REQUEST_INFORMATION")]
            speak=min(choices)[1] if choices else action.speak
        altered.append(replace(action,speak=speak))
        if session.record and session.frames[-1][i] is not None:
            session.frames[-1][i]["message"]=offers[speak].kind
    return altered


class GuidedMatch(Session55):
    def __init__(self,rules,seed,mode,from_tick,enabled,record=False,expected=None):
        super().__init__(rules,seed,mode,record=record)
        self.from_tick=from_tick
        self.guide=enabled
        self.expected=expected

    def actions(self,*args,**kwargs):
        if self.expected and self.world.tick==self.from_tick and fingerprint(self)!=self.expected:
            raise ValueError("Guidance branch does not match the audited starting state")
        actions,entries=super().actions(*args,**kwargs)
        if self.world.tick>=self.from_tick and self.world.opened:
            actions=guidance_actions(self,actions,self.guide)
        return actions,entries


def events_for(replay,start):
    speech={e["id"]:e for e in replay["events"] if e["kind"]=="speech" and e["tick"]>=start}
    notes={}
    for e in speech.values():
        if e["type"]=="REQUEST_INFORMATION":
            notes.setdefault("question",dict(tick=e["tick"]+1,runner=e["runner"],message=e["text"]))
    for e in replay["events"]:
        message=speech.get(e.get("id")) if e["kind"]=="speech_delivered" else None
        if not message or message["type"] not in EXIT_REPORTS:
            continue
        if message["relay"]:
            previous=notes.get("relay",{})
            if previous.get("hops",0)<message["hops"]:
                notes["relay"]=dict(tick=e["tick"],runner=message["runner"],receiver=e["receiver"],
                                    hops=message["hops"],root=message["root"])
        if message["reply"] is not None:
            notes.setdefault("reply",dict(tick=e["tick"],runner=message["runner"],receiver=e["receiver"]))
            question=speech.get(message["reply"])
            if question and question["type"]=="REQUEST_INFORMATION" and question["runner"]==e["receiver"]:
                notes["answered_question"]=dict(tick=question["tick"]+1,runner=question["runner"],
                                                  message=question["text"])
    for tick in range(max(1,start),len(replay["frames"])):
        now,before=replay["frames"][tick]["evacuation"],replay["frames"][tick-1]["evacuation"]
        for j,(a,b) in enumerate(zip(now,before)):
            if not a or not b:
                continue
            if a["goal"]=="exit" and b["goal"]!="exit" and any(item[1] in speech for item in a["incoming"]):
                notes.setdefault("redirected",dict(tick=tick+1,runner=j))
    return notes


def branches(item):
    parent,state=item
    source=reference(parent["source"])
    mode,seed,start=parent["mode"],parent["seed"],state["tick"]
    rules=rules_for(mode,parent["preset"])
    checkpoints={}
    for name,enabled in (("guided",True),("muted",False)):
        session=GuidedMatch(rules,seed,mode,start,enabled,record=True,expected=state["state"])
        label="Local dialogue intervention · scripted speech" if enabled else "Matched control · exit speech muted after fork"
        row,replay,_=run(mode,rules,seed,source,record=True,session=session,policy_label=label)
        notes=events_for(replay,start)
        checkpoints[name]=dict(row=row,events=notes)
    return dict(seed=seed,tick=start,parent=parent,state=state,**checkpoints)


def publish(case,folder,stem):
    parent=case["parent"]
    mode,seed,start=parent["mode"],parent["seed"],case["tick"]
    model=reference(parent["source"])
    rules=rules_for(mode,parent["preset"])
    links={}
    for name,enabled in (("guided",True),("muted",False)):
        session=GuidedMatch(rules,seed,mode,start,enabled,record=True,expected=case["state"]["state"])
        _,replay,_=run(mode,rules,seed,model,record=True,session=session,
                       policy_label="Local dialogue intervention · scripted speech" if enabled else "Matched control · exit speech muted after fork")
        path=folder/f"{stem}-{name}.json"
        save(path,replay)
        verify52(json.loads(path.read_text(encoding="utf-8")))
        links[name]=path.as_posix()
    return links


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,default=Path("artifacts/v55/bank/scenarios.json"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--recordings",type=Path,default=Path("artifacts/v55/recordings"))
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    bank=load_bank(args.bank)
    fixtures=source_items(bank,"heldout",("e2",))
    for parent,state in fixtures:
        resume_state(parent,state)
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        cases=list(pool.map(branches,fixtures))
    chosen=max(cases,key=lambda case:(len(case["guided"]["events"]),
                                     case["guided"]["row"]["escaped"]-case["muted"]["row"]["escaped"]))
    links=publish(chosen,args.recordings,"exit-dialogue")
    improved=[c for c in cases if c["guided"]["row"]["escaped"]>c["muted"]["row"]["escaped"]]
    impact=publish(improved[0],args.recordings,"exit-dialogue-benefit") if improved else None
    save(args.out,dict(rows=cases,showcase=chosen["seed"],links=links,benefit=impact,
                      assisted=len(improved),
                      worsened=sum(c["guided"]["row"]["escaped"]<c["muted"]["row"]["escaped"] for c in cases)))
    print(chosen["seed"],chosen["guided"]["events"],flush=True)


if __name__=="__main__":
    main()
