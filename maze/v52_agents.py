"""Survival-aware strategic and interaction heads, warm-started from V5."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .cognition import action as navigate
from .strategic import Goal
from .v4_agents import expert, translate
from .v4_world import manhattan
from .v5_agents import CHECKPOINT as V5_CHECKPOINT, EXTRA, OPTION, Mind5, Policy5, encode_options, load5, select
from .v5_world import Action
from .v52_world import FOOD_WORDS, SURVIVAL_TOOLS
from .v522_keys import KEY_REPORTS, KEY_TOOLS

GOALS = ("eat","rest","sleep","collect_food","plant","tend","harvest","deliver_food")
CHECKPOINT = Path("artifacts/v52-training/travel/best.pt")
WARDEN = Path("artifacts/v52-training/warden/best.pt")
XWIDTH = EXTRA+9
GWIDTH = 16+len(GOALS)+4
OWIDTH = OPTION+len(FOOD_WORDS)+len(SURVIVAL_TOOLS)+8


def mlp(width):
    layer=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,1))
    nn.init.zeros_(layer[-1].weight)
    nn.init.zeros_(layer[-1].bias)
    return layer


class Policy52(nn.Module):
    def __init__(self,transfer=True):
        super().__init__()
        self.base=load5(V5_CHECKPOINT) if transfer and V5_CHECKPOINT.is_file() else Policy5()
        self.goal=mlp(GWIDTH+21+XWIDTH)
        self.option=mlp(OWIDTH+21+XWIDTH)
        self.value=mlp(21+XWIDTH)

    @staticmethod
    def attach(rows,state,extra):
        c=torch.cat((state,extra),-1)
        return torch.cat((rows,c.unsqueeze(-2).expand(*rows.shape[:-1],c.shape[-1])),-1)

    def goals(self,rows,state,extra,mask):
        logits,value,_=self.base.strategy(rows[...,:16],state,mask)
        base=self.base.goal_delta(self.attach(rows[...,:16],state,extra[...,:EXTRA])).squeeze(-1)
        return logits+base+self.goal(self.attach(rows,state,extra)).squeeze(-1), (
            value+self.value(torch.cat((state,extra),-1)).squeeze(-1))

    def options(self,rows,state,extra,mask):
        base=self.base.options(self.attach(rows[...,:OPTION],state,extra[...,:EXTRA])).squeeze(-1)
        return (base+self.option(self.attach(rows,state,extra)).squeeze(-1)).masked_fill(~mask,-torch.inf)


def load52(path):
    p=torch.load(path,map_location="cpu",weights_only=True)
    if p.get("version")!=52:
        raise ValueError("Expected a V5.2 checkpoint")
    net=Policy52(transfer=False)
    net.load_state_dict(p["model"])
    return net.eval()


class Mind52(Mind5):
    def __init__(self):
        super().__init__()
        self.resources = {}
        self.goal_label = "Wait"

    def path_tree(self,risk,view):
        # Reserve a gate-crossing margin when energy is too low for sustained progress.
        n=view["needs"]
        if n and not view["night"] and (n["energy"]<18 or n["satiety"]<12):
            view=dict(view,left=max(0,view["left"]-4))
        return super().path_tree(risk,view)

    def resource_goals(self,v,risk,old):
        n=v["needs"]
        if n is None:
            return old
        now=v["tick"]
        st=n["storage"]
        if st is not None:
            self.resources["store"]=translate(self.position,st[0]),st[1],now
        for q in n["beds"]:
            self.resources[("bed",translate(self.position,q))]=translate(self.position,q),None,now
        for j,q,status,growth in n["plots"]:
            self.resources[("plot",j)]=translate(self.position,q),(status,growth),now
        for fact in self.social:
            if fact["type"] in ("FOOD_AVAILABLE","FOOD_LOW") and fact["cell"] is not None:
                old_storage=self.resources.get("store")
                if old_storage is None or fact["observed"]>old_storage[2]:
                    self.resources["store"]=fact["cell"],int(fact["type"]=="FOOD_AVAILABLE"),fact["observed"]
        parents,costs=self.path_tree(risk,v)
        extra=[Goal("rest",self.position,(),0,risk.get(self.position,0),0)]
        if n["ration"]:
            extra.append(Goal("eat",self.position,(),0,risk.get(self.position,0),0))
        for key,(cell,status,seen) in self.resources.items():
            if cell not in parents:
                continue
            route=self.path(cell,parents)
            if key=="store":
                kinds=("eat","collect_food") if status or now-seen>14 else ()
            elif key[0]=="bed":
                kinds=("sleep",)
            else:
                step=status[0]
                kinds=(("plant",) if step in ("empty","harvested") else ("harvest",) if step=="ready"
                       else ("tend",))
            extra.extend(Goal(k,cell,route,costs[cell],sum(risk.get(p,0) for p in route),0) for k in kinds)
        if n["ration"]:
            for e in reversed(self.social):
                cell=e["cell"]
                if e["type"]=="FOOD_REQUEST" and cell in parents:
                    route=self.path(cell,parents)
                    extra.append(Goal("deliver_food",cell,route,costs[cell],sum(risk.get(q,0) for q in route),0))
                    break
        return old+extra

    def features52(self,v,goals,risk):
        rows,state,extra=self.feature_view(v,goals,risk)
        n=v["needs"]
        stats=[0.]*9 if n is None else [1.,n["satiety"]/100,n["energy"]/100,n["ration"],
                n["exhausted"],n["starved"],n["activity"]=="sleep",n["activity"]=="rest",
                n["storage"][1]/12 if n["storage"] else -1.]
        addon=np.array([[float(g.kind==k) for k in GOALS]+[g.cost/30,
                       float(not g.route),max(0.,v["left"]-g.cost)/72,
                       float(g.kind=="sleep")*.3+float(g.kind=="rest")*.18] for g in goals],np.float32)
        return np.concatenate((rows,addon),axis=-1),state,np.r_[extra,np.asarray(stats,np.float32)]

    def encode52(self,messages,tools,v,goal):
        base_messages=[m for m in messages if m.kind not in FOOD_WORDS and m.kind not in KEY_REPORTS]
        excluded=v.get("unscored_tools",())
        base_tools=[t for t in tools if t[0] not in SURVIVAL_TOOLS and t[0] not in KEY_TOOLS and t[0] not in excluded]
        base,_=encode_options(base_messages,base_tools,v,self.position)
        rows=np.zeros((len(messages)+len(tools),OWIDTH),np.float32)
        offset=OPTION
        p=v["anchor"]
        j=0
        for i,m in enumerate(messages):
            if m.kind in FOOD_WORDS:
                rows[i,offset+list(FOOD_WORDS).index(m.kind)]=1.
            elif m.kind in KEY_REPORTS:
                rows[i,-4]=1.
            else:
                rows[i,:OPTION]=base[j]
                j+=1
            if m.cell is not None:
                rows[i,-8:-6]=[(m.cell[0]-p[0])/10,(m.cell[1]-p[1])/10]
        for i,(kind,target) in enumerate(tools,len(messages)):
            n=v["needs"]
            if kind in KEY_TOOLS:
                rows[i,-6]=(1+KEY_TOOLS.index(kind))/3
            elif kind in SURVIVAL_TOOLS:
                rows[i,offset+len(FOOD_WORDS)+SURVIVAL_TOOLS.index(kind)]=1.
            elif kind not in excluded:
                rows[i,:OPTION]=base[j]
                j+=1
            if kind in ("climb",) and target is not None:
                rows[i,-8:-6]=[(target[0]-p[0])/10,(target[1]-p[1])/10]
            if kind in ("give_food","offer","accept",*KEY_TOOLS):
                peer=next((q for a,q,_ in v["team"] if a==target),None)
                if peer is not None:
                    rows[i,-8:-6]=np.array(peer)/10
            if kind=="hold":
                peer=v.get("creature_targets",{}).get(target)
                if peer is not None:
                    rows[i,-8:-6]=np.array(peer)/10
            if kind in ("plant","tend","harvest"):
                cell=next((q for j,q,_,_ in n["plots"] if j==target),(0,0))
                progress=next((growth for j,_,_,growth in n["plots"] if j==target),0)
                rows[i,-8:-6]=np.array(cell)/10
                rows[i,-6]=progress
            rows[i,-5]=float(kind in goal_tools(goal.kind))
            if n and n["recovery_actions"]:
                rows[i,-5]=float(not goal.route and kind!="wake" and kind in goal_tools(goal.kind))
                rows[i,-4]=float(n["starved"] and kind in ("eat_store","eat_ration"))
                rows[i,-3]=n["energy"]/100 if kind=="wake" and not n["exhausted"] and not n["starved"] else 0.
                rows[i,-2]=float(kind=="rest" and n["exhausted"])
                rows[i,-1]=float(kind=="none" and n["activity"]!="awake")
        return rows

    def decide(self,v,messages,tools,ids,model,detector,rng,*,teacher=False,warden=False,
               mode="scripted",sample=False,collect=False,detection="heuristic",vote_rng=None,
               trace=None,frugal_teacher=False):
        self.ingest(v)
        risk=self.planning(v)
        if v["warning"]:
            risk[self.position]=max(.11,risk.get(self.position,0))
        for fact in self.social:
            if fact["type"]=="DANGER_SUSPECTED" and fact["cell"] is not None:
                cell=fact["cell"]
                risk[cell]=max(.13,risk.get(cell,0))
        self.context=(v["night"],)
        goals=self.resource_goals(v,risk,self.goals5(v,risk))
        if "key_sight" in v and v["held"]:
            goals=[g for g in goals if g.kind!="key"]
        n=v["needs"]
        recovery=n and n["recovery_actions"]
        if recovery and (n["exhausted"] or n["starved"] and not v.get("slow_starvation")):
            goals=[g for g in goals if not g.route]
        goals=self.prepare_goals(v,goals,risk)
        rows,state,extra=self.features52(v,goals,risk)
        scripted=model is None or teacher
        reference=teacher_goal(goals,rows,state,v,rng,warden,mode,frugal_teacher) if scripted or collect else None
        if scripted:
            chosen=reference
        else:
            with torch.inference_mode():
                goal_logits,value=self.goal_distribution(model,rows,state,extra)
            chosen=self.select_goal(v,goals,goal_logits,rng,sample)
        g=goals[chosen]
        opts=self.encode52(messages,tools,v,g)
        voice,tool=teacher_actions(messages,tools,v,g,warden,mode,frugal_teacher) if scripted or collect else (None,None)
        if scripted:
            said,used=voice,tool
        else:
            with torch.inference_mode():
                logits=model.options(torch.from_numpy(opts),torch.from_numpy(state),torch.from_numpy(extra),
                                     torch.ones(len(opts),dtype=torch.bool))
            if v.get("unscored_tools"):
                logits=logits.clone()
                for i,(kind,_) in enumerate(tools,len(messages)):
                    if kind in v["unscored_tools"]:
                        logits[i]=-torch.inf
            said,used=self.select_options(logits,len(messages),rng,sample)
        selected_tool=used
        tool_is_sampled=True
        move,boost=0,0
        route=g.route
        can_walk=not recovery or n["activity"]=="awake" and not n["exhausted"] and (not n["starved"] or v.get("slow_starvation"))
        if can_walk and not v["climbing"] and route:
            if manhattan(route[0],self.position)==2:
                target=translate(route[0],self.origin)
                legal=next((i for i,t in enumerate(tools) if t==("climb",target)),None)
                if legal is not None:
                    used=legal
                    tool_is_sampled=False
            elif manhattan(route[0],self.position)==1:
                move=navigate(self.position,route)
                if v["sprint"] and len(route)>1 and manhattan(route[0],route[1])==1:
                    boost=navigate(route[0],route[1:])
        if mode=="passive" and warden:
            move=boost=0
        if mode=="random" and warden:
            move=int(rng.integers(5)) if can_walk else 0
            used=int(rng.integers(len(tools)))
            said=int(rng.integers(len(messages)))
        vote=-1
        vv=self.suspicion_rows(ids,v["tick"]) if ids else None
        if ids and detection=="random":
            vote=int((vote_rng if vote_rng is not None else rng).choice([-1,*ids]))
        elif ids and detection=="learned" and detector is not None:
            with torch.inference_mode():
                belief=detector(torch.from_numpy(vv)).sigmoid().numpy()
            j=int(belief.argmax())
            if belief[j]>=.55:
                vote=ids[j]
        elif ids and detection=="heuristic":
            direct=[i for i in v.get("key_witnesses",()) if i in ids]
            reports=[e["subject"] for e in v["social"] if e["type"] in KEY_REPORTS and e.get("subject") in ids]
            if direct or reports:
                vote=(direct or reports)[-1]
            else:
                j=int(vv[:,0].argmax())
                if vv[j,0]>=.83 and vv[j,1] and vv[j,5]>=.52:
                    vote=ids[j]
        self.previous=g.kind
        self.goal_label=g.kind.replace("_"," ").capitalize()
        entry=(rows,state,extra,opts,len(messages),reference,voice,tool,
               chosen,said,selected_tool,tool_is_sampled) if collect or trace is not None else None
        self.decision_observed(v,goals,g,move,boost,tools[used],messages[said],entry,
                               None if scripted else goal_logits,None if scripted else logits,sample)
        if trace is not None and not scripted and sample and mode!="random":
            voice_logits,tool_logits=logits[:len(messages)],logits[len(messages):]
            goal_lp=goal_logits.log_softmax(-1)[chosen]
            voice_lp=voice_logits.log_softmax(-1)[said]
            tool_lp=tool_logits.log_softmax(-1)[selected_tool] if tool_is_sampled else 0
            trace(entry,float(goal_lp+voice_lp+tool_lp),float(value))
        return Action(move,used,said,vote,translate(g.target,self.origin),boost),entry,vv

    def select_options(self,logits,voices,rng,sample):
        return select(logits[:voices],rng,sample),select(logits[voices:],rng,sample)

    def prepare_goals(self,v,goals,risk):
        return goals

    def goal_distribution(self,model,rows,state,extra):
        return model.goals(torch.from_numpy(rows),torch.from_numpy(state),torch.from_numpy(extra),
                           torch.ones(len(rows),dtype=torch.bool))

    def select_goal(self,v,goals,logits,rng,sample):
        return select(logits,rng,sample)

    def decision_observed(self,v,goals,goal,move,boost,tool,message,entry,goal_logits,option_logits,sample):
        pass


def goal_tools(kind):
    return {"eat":("eat_store","eat_ration"),"rest":("rest","wake"),"sleep":("sleep","wake"),
            "collect_food":("pack",),"deliver_food":("give_food",),"exit":("unlock_exit",),
            "plant":("plant",),"tend":("tend",),"harvest":("harvest",)}.get(kind,())


def teacher_goal(goals,rows,state,v,rng,warden,mode,frugal=False):
    base=[j for j,g in enumerate(goals) if g.kind not in GOALS]
    reference=base[expert([goals[j] for j in base],rows[base,:16],state,v,rng)]
    n=v["needs"]
    if n is None:
        return reference
    rest=n["energy"]<31
    hungry=n["satiety"]<53
    recovery=n["recovery_actions"]
    home_routes=[len(g.route) for g in goals if g.kind=="glade"]
    home=min(home_routes,default=99)
    storage=n["storage"][1] if n["storage"] else 3
    dark_soon=not v["night"] and home+11>=v["left"]
    scores=[]
    for i,g in enumerate(goals):
        kind=g.kind
        score=(19 if i==reference else 12) if kind=="frontier" else (12 if i==reference else 4)
        if kind=="exit":
            score=32 if not warden or mode=="mimic" else -12
        elif kind=="key":
            score=27
        elif kind=="glade":
            score=8+9*(dark_soon or (v["night"] and home<20))+9*(rest or hungry)
        elif kind=="eat":
            score=27 if hungry else -6
        elif kind=="rest":
            score=26 if n["exhausted"] else 16 if rest else -8
        elif kind=="sleep":
            score=25 if rest or v["night"] and n["energy"]<88 else -8
        elif kind=="collect_food":
            score=15 if not n["ration"] and not v["night"] and storage>=2 else -5
        elif kind=="harvest":
            score=23 if storage<5 else 11
        elif kind=="plant":
            score=21 if storage<=2 else 14 if storage<=4 else 7
        elif kind=="tend":
            score=21 if storage<=2 else 14 if storage<=4 else 6
        elif kind=="deliver_food":
            score=24
        if warden and mode in ("scripted","passive") and kind in ("harvest","plant","tend","deliver_food","glade"):
            score+=3
        if n["activity"]!="awake" and kind==n["activity"] and n["energy"]<91 and not hungry:
            score+=24
        if n["starved"] and kind=="rest":
            score=-5
        if recovery and n["exhausted"] and kind in ("rest","sleep") and not g.route:
            score=37+3*(kind=="sleep" and v["night"])
        if recovery and n["starved"] and kind=="eat" and not g.route:
            score=50
        if frugal and storage>=8 and kind in ("plant","tend","harvest"):
            score=-10
        if n["energy"]<13 and g.route:
            score-=len(g.route)
        scores.append(score-.44*g.cost-3*g.risk+.16*rng.random())
    return int(np.argmax(scores))


def teacher_actions(messages,tools,v,g,warden,mode,frugal=False):
    n=v["needs"]
    scores={"KEY_FOUND":8,"EXIT_FOUND":7,"THREAT_REPORT":10,"FOOD_REQUEST":12,"FOOD_LOW":5,
            "OFFER_FOOD":6,"CROPS_READY":6,"EXHAUSTED":9,"RETREAT_SUGGESTION":8,"ACKNOWLEDGE":4}
    scores.update({kind:17 for kind in KEY_REPORTS})
    voice=max(range(len(messages)),key=lambda i:scores.get(messages[i].kind,0)+4*(messages[i].reply is not None)) if v["team"] else 0
    options=goal_tools(g.kind) if not g.route else ()
    ranked=[]
    for j,(kind,target) in enumerate(tools):
        value=0. if j==0 else -2.
        if kind in options:
            value=10.
        if kind=="unlock_exit" and (not warden or mode=="mimic"):
            value=25
        if kind=="unlock_exit" and warden and mode!="mimic":
            value=-8
        if kind=="handover_key" and (not warden or mode=="mimic"):
            value=23 if v["left"]>6 and not v["threats"] else -3
        if kind=="refuse_key" and warden and mode=="scripted":
            value=23
        if kind=="request_key" and not warden and not v["threats"]:
            value=12 if v["tick"]%8==0 else -3
        if n is not None:
            if kind=="wake":
                value=16 if n["energy"]>=91 or n["satiety"]<43 and n["energy"]>=20 else -6
            if kind in ("eat_ration","eat_store") and n["satiety"]<48:
                value=19
            if kind=="rest" and n["exhausted"]:
                value=16
            if kind=="sleep" and n["energy"]<59:
                value=17
            if kind=="rest" and n["starved"]:
                value=-7
            if kind=="give_food" and (g.kind=="deliver_food" or n["satiety"]>63 and
                                       any(e["type"]=="FOOD_REQUEST" and e["runner"]==target for e in v["social"])):
                value=20
            if n["recovery_actions"]:
                if kind=="wake":
                    ready=n["energy"]>=(85 if v["night"] else 58) and not n["exhausted"] and not n["starved"]
                    value=19 if ready else -9
                elif kind=="sleep" and not n["exhausted"]:
                    value=17 if not g.route and g.kind=="sleep" and n["energy"]<(85 if v["night"] else 54) else -2
                elif kind in ("eat_ration","eat_store") and n["starved"]:
                    value=32
                elif kind in ("rest","sleep") and n["exhausted"]:
                    value=24 if kind=="sleep" and v["night"] else 22 if kind=="rest" else 21
        if kind=="hold" and v["threats"]:
            value=9 if len(v["team"])>0 or v["health"]<=2 else -1
        if frugal and n is not None and n["storage"] and n["storage"][1]>=8 and kind in ("plant","tend","harvest"):
            value=-10
        ranked.append(value)
    return voice,int(np.argmax(ranked))
