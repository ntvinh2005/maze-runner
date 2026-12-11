"""Run and verify Great Expedition matches."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch

from .v4_match import ADMINS, save
from .v52_match import verify52
from .v53 import init_worker
from .v55 import actor_for
from .v56_navigation import Schedule
from .v57 import ADMIN_NAMES, Session57, load_macro
from .v57_agents import BoundedScorer
from .v581 import Session581, match as match_skills
from .v59_actor import Actor59, MODEL_SCHEMA, Mind59
from .v59_world import CALENDAR, ECONOMY, loyal_reward, make_world, reward_snapshot, setup59

ROOT=Path("artifacts/v59")
CHECKPOINT=ROOT/"actor.pt"
RUNNERS={"expedition-c2":"V5.9 · Frozen A0 and C2",
         "expedition-d2":"V5.9 · Historical D2 and C2",
         "expedition-e6":"V5.9 · Historical E6 and C2",
         "expedition-learned":"V5.9 · Option PPO pilot (experimental)"}


@lru_cache(maxsize=3)
def load_actor(path=CHECKPOINT):
    body=torch.load(path,map_location="cpu",weights_only=True)
    if body["schema"]!=MODEL_SCHEMA:
        raise ValueError("Incompatible Expedition actor checkpoint")
    actor=Actor59()
    actor.load_state_dict(body["actor"])
    return actor.eval()


class Session59(Session581):
    def __init__(self,rules,seed,runner,record=False,model=None,training=False,interval=6,history="full"):
        self.arm="e6" if runner=="expedition-e6" else "e1" if runner=="expedition-d2" else "e0"
        self.first_sunset=self.at_unlock=None
        self.active_ticks=self.hunger_blocks=self.energy_blocks=0
        self.analytics=[]
        self.energy_counts=Counter()
        self.motion=Counter()
        self.reward_parts=Counter()
        self.before=None
        world=make_world(rules,seed)
        ref=BoundedScorer(load_macro()) if runner=="expedition-d2" and rules.team_tasks else None
        Session57.__init__(self,rules,seed,ref,record,world)
        schedule=Schedule.from_rules(rules)
        if runner=="expedition-e6":
            from .v581 import checkpoint
            from .v581_agents import ARMS,SkillMind
            self.minds=[m if i==world.saboteur else SkillMind(schedule,ARMS["e6"],checkpoint("e6"),record=record)
                        for i,m in enumerate(self.minds)]
        if runner=="expedition-learned":
            actor=model if model is not None else load_actor()
            self.minds=[m if i==world.saboteur else Mind59(schedule,actor,record=record,
                        training=training,interval=interval,history=history) for i,m in enumerate(self.minds)]

    def offers(self,w,i):
        if isinstance(self.minds[i],Mind59):
            return w.dialogue.offers(w,i)
        return super().offers(w,i)

    def actions(self,*args,**kwargs):
        w=self.world
        self.before=reward_snapshot(w)
        for i,m in enumerate(self.minds):
            if not isinstance(m,Mind59) or not w.active(i):
                continue
            evidence=list(w.social[i].rows(w.tick,w.positions[i],w.rules.population))
            if m.history=="none":
                evidence=[(j,[0.]*len(row)) for j,row in evidence]
            elif m.history=="capability":
                evidence=[(j,row[:7]+[0.]*(len(row)-7)) for j,row in evidence]
            elif m.history=="shuffle":
                evidence=[(j,evidence[-k-1][1]) for k,(j,_) in enumerate(evidence)]
            m.peers59=evidence
        return super().actions(*args,**kwargs)

    def observe(self,actions,events):
        super().observe(actions,events)
        w=self.world
        _,parts=loyal_reward(w,self.before)
        self.reward_parts.update(parts)
        for ledger in w.energy_ledger:
            for reason,_,real in ledger:
                self.energy_counts[reason]+=real
        self.motion.update(steps=sum(map(len,w.walks)),stationary=sum(
            before>0 and not escaped and not path for before,escaped,path in zip(*self.before[:2],w.walks)))
        if self.record:
            opts=[getattr(m,"detail",None) if self.before[0][i]>0 and not self.before[1][i] else None
                  for i,m in enumerate(self.minds)]
            self.analytics.append(dict(energy=w.energy_ledger,walks=w.walks,knowledge=w.evidence,
                                       options=opts,reward=parts))


def match(seed,rules,actor=None,runner="expedition-c2",admin="static",warden="scripted",record=False,
          model=None,session=None):
    actor=actor if actor is not None else actor_for()
    session=session or Session59(rules,seed,runner,record,model)
    row,data=match_skills(seed,rules,actor,session.arm,admin,warden,record,
                          session=session,label=RUNNERS[runner])
    row.update(energy_causes=dict(session.energy_counts),movement=dict(session.motion),
               loyal_reward=sum(session.reward_parts.values()),loyal_reward_parts=dict(session.reward_parts))
    if data:
        data["schema"]=59
        w=session.world
        data["expedition"]={"records":session.analytics}
        # Initial actor evidence is sampled from the same seeded initial world.
        data["expedition"]["initial"]=make_world(rules,seed).evidence
    return row,data


def main():
    init_worker()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--size",type=int,choices=CALENDAR,default=31)
    p.add_argument("--preset",default="farming")
    p.add_argument("--economy",choices=(ECONOMY,"legacy","balanced"),default=ECONOMY)
    p.add_argument("--runner",choices=RUNNERS,default="expedition-c2")
    p.add_argument("--admin",choices=[*ADMINS,*ADMIN_NAMES,"residual58"],default="static")
    p.add_argument("--board",action="store_true")
    p.add_argument("--warden",choices=("mimic","passive","scripted","learned"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,default=CHECKPOINT)
    p.add_argument("--reference-bias",type=float)
    args=p.parse_args()
    rules=setup59(args.preset,args.size,economy=args.economy,discovery_log=True,shared_board=args.board,
                  mode="hidden" if args.warden else "specialized")
    model=load_actor(args.checkpoint) if args.runner=="expedition-learned" else None
    if args.reference_bias is not None:
        if model is None or not 0<=args.reference_bias<=6:
            p.error("Reference-bias ablations require a learned actor and a bias between 0 and 6")
        model.reference_bias=args.reference_bias
    row,data=match(args.seed,rules,runner=args.runner,admin=args.admin,warden=args.warden or "scripted",
                   record=True,model=model)
    if args.reference_bias is not None:
        data["policies"]["runner"]+=f" · reference bias {args.reference_bias} ablation"
        data["expedition"]["reference_bias"]=args.reference_bias
    save(args.out,data)
    assert verify52(data)
    print(row,flush=True)


if __name__=="__main__":
    main()
