"""Born to Learn matches, compatible controls and independent factorized policy."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import torch

from .v4_match import ADMINS, save
from .v52_match import verify52
from .v53 import init_worker
from .v55 import actor_for
from .v56_navigation import Schedule
from .v57 import ADMIN_NAMES, Session57
from .v581 import match as match_skills
from .v59 import Session59
from .v591_actor import FactorPolicy, Mind591, SCHEMA
from .v591_world import HUNGER, Rules591, make_world, setup591

ROOT=Path("artifacts/v591")
CHECKPOINT=ROOT/"actor.pt"
ARENA_CHECKPOINT=ROOT/"actor.best.pt"
RUNNERS={"born-c2":"V5.9.1 · Frozen A0/C2",
         "born-learned":"V5.9.1 · Autonomous factorized policy · experimental"}


def load_actor(path=None):
    if path is None:
        path=ARENA_CHECKPOINT if ARENA_CHECKPOINT.is_file() else CHECKPOINT
    path=Path(path)
    return _read_actor(path,path.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _read_actor(path,modified):
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data["schema"]!=SCHEMA:
        raise ValueError("Incompatible Born to Learn checkpoint")
    model=FactorPolicy()
    model.load_state_dict(data["actor"])
    model.checkpoint_info=dict(sha256=sha256(path.read_bytes()).hexdigest(),ticks=data.get("ticks",0),name=path.name)
    return model.eval(),data.get("config",{})


class Session591(Session59):
    def __init__(self,rules,seed,runner,record=False,model=None,training=False,
                 history="full",interval=4,temperature=.55,sample=False,audit=False,experiment=None):
        self.arm="e0"
        self.first_sunset=self.at_unlock=None
        self.active_ticks=self.hunger_blocks=self.energy_blocks=0
        self.analytics=[]
        self.energy_counts=Counter()
        self.motion=Counter()
        self.reward_parts=Counter()
        self.before=None
        self.sample_policy=training or sample
        self.history=history
        self.audit=audit
        self.tool_audit=Counter()
        w=make_world(rules,seed)
        self.initial_evidence=w.evidence
        Session57.__init__(self,rules,seed,None,record,w)
        if runner=="born-learned":
            if model is None:
                model,meta=load_actor()
                interval=meta.get("interval",interval)
                temperature=meta.get("temperature",temperature)
                experiment=meta.get("experiment") if experiment is None else experiment
            self.minds=[m if i==w.saboteur else Mind591(Schedule.from_rules(rules),record=record,
                        interval=interval,temperature=temperature,experiment=experiment) for i,m in enumerate(self.minds)]
            for mind in self.minds:
                if isinstance(mind,Mind591):
                    mind.audit_tools=audit
        elif experiment and experiment.get("tactics")=="hunger":
            for mind in self.minds:
                mind.experimental_hunger_tactics=True

    def offers(self,w,i):
        if isinstance(self.minds[i],Mind591):
            return w.dialogue.offers(w,i)
        return super().offers(w,i)

    def actions(self,model,warden_model,runner,warden,detector,detection,**kwargs):
        w=self.world
        if not any(isinstance(m,Mind591) for m in self.minds):
            result=super().actions(model,warden_model,runner,warden,detector,detection,**kwargs)
            if self.audit:
                for i,action in enumerate(result[0]):
                    if not w.active(i):
                        continue
                    tools=w.tools(i)
                    legal={kind for kind,_ in tools}&{"pack","give_food","eat_ration","board_read","board_write"}
                    for kind in legal:
                        self.tool_audit["legal-"+kind]+=1
                        self.tool_audit["issued-"+kind]+=tools[action.tool][0]==kind
            return result
        from .v59_world import reward_snapshot
        from .v5_world import Action
        self.before=reward_snapshot(w)
        batch=[]
        self.route_changes=[]
        for i,m in enumerate(self.minds):
            if not w.active(i):
                batch.append(Action())
                continue
            self.transitions+=1
            self.active_ticks+=1
            self.hunger_blocks+=bool(w.starved[i])
            self.energy_blocks+=bool(w.exhausted[i])
            if isinstance(m,Mind591):
                peers=list(w.social[i].rows(w.tick,w.positions[i],w.rules.population))
                if self.history=="none":
                    peers=[(j,[0.]*len(row)) for j,row in peers]
                elif self.history=="capability":
                    peers=[(j,row[:7]+[0.]*(len(row)-7)) for j,row in peers]
                elif self.history=="shuffle":
                    peers=[(j,peers[-k-1][1]) for k,(j,_) in enumerate(peers)]
                m.peer_observations=peers
                action,_,_=m.decide(w.local[i],self.offers(w,i),w.tools(i),(),model,None,self.rng[i],
                                    sample=self.sample_policy)
            else:
                actor=warden_model if warden=="learned" else None
                if warden=="mimic":
                    actor=actor_for()
                action,_,_=m.decide(w.local[i],self.offers(w,i),w.tools(i),(),actor,None,self.rng[i],
                                    warden=warden!="mimic",mode=warden,detection="none")
            batch.append(action)
        return batch,[]


def match(seed,rules,runner="born-c2",admin="static",warden="scripted",record=False,model=None,**settings):
    if runner=="born-learned" and model is None:
        model,config=load_actor()
        for key in ("temperature","interval","experiment"):
            if key in config:
                settings.setdefault(key,config[key])
    session=Session591(rules,seed,runner,record,model,**settings)
    policy=actor_for() if runner=="born-c2" else model
    row,data=match_skills(seed,rules,policy,"e0",admin,warden,record,
                          session=session,label=RUNNERS[runner])
    counts=Counter()
    for m in session.minds:
        if isinstance(m,Mind591):
            counts.update(m.option_counts)
    row.update(learned=dict(counts),energy_causes=dict(session.energy_counts),movement=dict(session.motion),
               loyal_reward=sum(session.reward_parts.values()))
    if settings.get("experiment"):
        row["physics_variant"]=dict(settings["experiment"])
    if session.audit:
        audit=dict(session.tool_audit or {k:v for k,v in counts.items() if k.startswith(("legal-","issued-","probability-"))})
        row["opportunities"]=audit
        row["executed"]=dict(Counter(event["kind"] for event in session.world.events
                                     if event["kind"] in ("pack","give_food","board_read","board_publish","eat","recovered")))
    if data:
        data["schema"]=591
        data["expedition"]=dict(records=session.analytics,initial=session.initial_evidence)
        data["training_mode"]="sampled" if settings.get("sample") else "greedy"
        if runner=="born-learned":
            data["policies"]["checkpoint"]=getattr(model,"checkpoint_info",{"ticks":0})
    return row,data


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--size",type=int,default=17)
    p.add_argument("--preset",default="farming")
    p.add_argument("--economy",choices=Rules591.allowed_economies,default=HUNGER)
    p.add_argument("--runner",choices=RUNNERS,default="born-c2")
    p.add_argument("--admin",choices=[*ADMINS,*ADMIN_NAMES,"residual58"],default="static")
    p.add_argument("--warden",choices=("passive","mimic","scripted","learned"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,default=CHECKPOINT)
    p.add_argument("--history",choices=("full","none","capability","shuffle"),default="full")
    p.add_argument("--interval",type=int)
    p.add_argument("--sample",action="store_true")
    p.add_argument("--no-board",action="store_true")
    p.add_argument("--starvation-stride",type=int,default=2)
    args=p.parse_args()
    rules=setup591(args.preset,args.size,economy=args.economy,discovery_log=True,shared_board=not args.no_board,
                   starvation_stride=args.starvation_stride,mode="hidden" if args.warden else "specialized")
    model,cfg=load_actor(args.checkpoint) if args.runner=="born-learned" else (None,{})
    row,data=match(args.seed,rules,args.runner,args.admin,args.warden or "scripted",True,model,
                   temperature=cfg.get("temperature",.55),interval=args.interval or cfg.get("interval",4),
                   history=args.history,sample=args.sample,experiment=cfg.get("experiment"))
    save(args.out,data)
    assert verify52(data)
    print(row,flush=True)


if __name__=="__main__":
    main()
