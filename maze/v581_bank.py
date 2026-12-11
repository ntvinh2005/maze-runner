"""Paired outcomes from genuine trajectories and labeled controlled food fixtures."""
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from .v4_layout import flood
from .v4_match import digest
from .v5_world import Action
from .v57 import load_macro
from .v57_admin import controller_for
from .v57_agents import BoundedScorer
from .v58_learning import actor, outcome
from .v581 import Session581, setup_arm
from .v581_agents import SKILLS, exact, family

PRESETS=("farming","light","strong-night")
HORIZONS=(12,32,64)
SPLITS={"train":5811000,"dev":5814000,"audit":5817000}
CONTROL_ARGS=("learned","mimic",None,"heuristic")


def manifest(repeats):
    """Independent seed streams and balanced planned strata, even on early stop."""
    rng=np.random.default_rng(5810)
    jobs=[]
    settings=list(product(SPLITS,PRESETS,SKILLS))
    offsets={split:rng.permutation(2200).tolist() for split in SPLITS}
    for batch in range(repeats):
        rotation=rng.permutation(len(settings))
        for index in rotation:
            split,preset,skill=settings[index]
            if split!="train" and batch%2:
                continue
            seed=SPLITS[split]+offsets[split].pop()
            continuation=("independent","bounded","skill_reference")[int(rng.integers(3))]
            jobs.append(dict(seed=seed,split=split,preset=preset,skill=skill,batch=batch,
                             continuation=continuation,terminal=bool(rng.random()<.27),
                             admin="timed57" if skill=="coordination" and batch%2 else "static",
                             fixture="controlled_food" if skill=="food" else "trajectory"))
    return jobs


def reference(mind,v):
    n=v["needs"]
    choices=mind.options_now
    for j,o in enumerate(choices):
        c=o.choice
        if c.action=="TASK_ACCEPT" and c.task=="food" and n and n["ration"] and n["satiety"]>15:
            return j
        if c.action=="eat_ration" and n and n["satiety"]<=31 and c.task in ("personal","food"):
            return j
        if c.action=="continue" and c.task=="food":
            plan=next((p for p in v["local_tasks"] if p["id"]==o.task_id),None)
            if plan and v["id"]==plan["partner"] and n and n["ration"] and n["satiety"]>14:
                return j
        if c.action=="continue" and c.task=="escort" and not v["held"]:
            return j
    return None


def new_session(job):
    kwargs={}
    if job["fixture"]=="controlled_food":
        style=job["batch"]%3
        kwargs=dict(initial_satiety=(22.,34.,16.)[style],initial_food=(3,5,1)[style])
        if job.get("recipe")=="relay":
            kwargs=dict(initial_satiety=14. if style!=2 else 26.,initial_food=(2,1,5)[style])
    rules=setup_arm("e6",job["preset"],**kwargs)
    s=Session581(rules,job["seed"],"e6",training=True)
    s.trace_prefix=[]
    return s


def controller(name):
    return controller_for(name) if name!="static" else None


def step(s,admin=None,manual=None):
    w=s.world
    w.advance_admin()
    pair=None
    if admin and w.opportunity:
        legal=w.options()
        pair=legal[admin(w,legal,s.admin_rng)]
        w.edit(pair,legal)
    if manual is None:
        manual,_=s.actions(actor(),None,*CONTROL_ARGS)
    w.step5(manual)
    if s.trace_prefix is not None:
        s.trace_prefix.append(dict(actions=[asdict(a) for a in manual],edit=pair))


def candidate_view(s,i):
    preview=deepcopy(s)
    preview.trace_prefix=None
    mind=preview.minds[i]
    mind.capture=True
    mind.continuation=None
    mind.forced_index=None
    preview.actions(actor(),None,*CONTROL_ARGS)
    return mind


def arm_continuation(s,label):
    if label=="bounded":
        scorer=BoundedScorer(load_macro())
        for m in s.minds:
            m.scorer=scorer
    elif label=="skill_reference":
        for m in s.minds:
            m.skill_reference=True


def horizon_labels(w,origin,event_start):
    values=outcome(w,origin,event_start)
    return [*values,1.8*float(all(w.escaped)) if w.done else None]


def rollout(source,i,signature,job):
    s=deepcopy(source)
    s.trace_prefix=None
    arm_continuation(s,job["continuation"])
    w=s.world
    origin={"tick":w.tick,"frozen":w.metrics["exhausted_ticks"]+w.metrics["hungry_ticks"]}
    first=len(w.events)
    start=w.tick
    admin=controller(job["admin"])
    selected=s.minds[i]
    selected.continuation=signature
    horizons=(*HORIZONS,None) if job["terminal"] else HORIZONS
    if job["terminal"] and job["skill"] in ("escort","coordination"):
        horizons=(*HORIZONS,128,None)
    out=[]
    for horizon in horizons:
        while not w.done and (horizon is None or w.tick-start<horizon):
            step(s,admin)
            selected.continuation=None
        out.append(horizon_labels(w,origin,first))
    events=w.events[first:]
    return dict(values=out,ticks=w.tick-start,terminal=w.done,alive=sum(h>0 for h in w.health),
                escaped=sum(w.escaped),delivery=w.opened,
                food=sum(e["kind"]=="give_food" for e in events),
                packed=sum(e["kind"]=="pack" for e in events),
                carried_meals=sum(e["kind"]=="eat" and e.get("source")=="eat_ration" for e in events),
                escort_steps=sum(e["kind"]=="escort_step" for e in events),
                recovered=sum(e["kind"]=="recovered" for e in events))


def capture(s,i,job,only=None):
    if s.world.pending is not None:
        return None
    view=candidate_view(s,i)
    choices=[0]
    by_action={}
    for j,o in enumerate(view.options_now):
        if j and family(o.choice)==job["skill"] and (only is None or o.choice.action in only):
            by_action.setdefault(o.choice.action,[]).append(j)
    rng=np.random.default_rng([job["seed"],s.world.tick,i,581])
    random_order=list(rng.permutation(list(by_action)))
    for name in random_order[:3]:
        choices.append(int(rng.choice(by_action[name])))
    if len(choices)==1:
        return None
    candidates=[exact(view.options_now[j].choice,view.options_now[j].task_id) for j in choices]
    arms=[] if job.get("prefix_only") else [rollout(s,i,action,job) for action in candidates]
    recorded_prefix=list(s.trace_prefix) if job.get("prefix_only") else None
    return dict(tick=s.world.tick,runner=i,recorded_prefix=recorded_prefix,prefix=digest(dict(snapshot=s.world.snapshot(),events=s.world.events,
                    rng=[r.bit_generator.state for r in s.rng])),
                candidates=candidates,features=view.features_now[choices].tolist(),branches=arms)


def choose_actor(s,job):
    w=s.world
    skill=job["skill"]
    if skill=="prepare":
        for i,v in enumerate(w.local):
            if v and v["needs"] and v["needs"]["storage"] and not v["held"]:
                n=v["needs"]
                if (n["storage"][1]>0 or n["energy"]<70) and n["activity"]=="awake":
                    return i
        return None
    actors=[]
    for i in range(w.rules.population):
        if not w.active(i):
            continue
        offers=w.dialogue.offers(w,i)
        if skill=="escort":
            supported=any(p.task=="escort" for p in offers) or any(p.kind=="escort" and p.status=="committed"
                        for p in w.dialogue.tasks[i].values())
        else:
            supported=any(p.task in ("resource","expedition","rendezvous","evacuate") for p in offers)
        if supported:
            actors.append(i)
    if actors:
        return actors[(w.tick+job["batch"])%len(actors)]
    return None


def force_once(s,i,signature,admin=None):
    s.minds[i].continuation=signature
    step(s,admin)
    s.minds[i].continuation=None


def local_action(s,i,name,kind=None,peer=None):
    mind=candidate_view(s,i)
    return next((exact(o.choice,o.task_id) for o in mind.options_now if o.choice.action==name
                 and (kind is None or o.choice.task==kind) and (peer is None or o.choice.peer==peer)),None)


def walk(w,i,target):
    from .world import MOVES
    from .v4_layout import neighbors
    distances=flood(w.board,target)
    p=w.positions[i]
    options=[q for q in neighbors(p) if w.edge(p,q) and w.home(q) and q in distances]
    if p==target or not options:
        return Action()
    q=min(options,key=lambda q:(distances[q],q))
    if distances[q]>=distances.get(p,999):
        return Action()
    return Action(move=MOVES.index((q[0]-p[0],q[1]-p[1])))


def food_source(s,job):
    w=s.world
    donor=job["seed"]%w.rules.population
    recipient=(donor+1)%w.rules.population
    glade=[p for p in flood(w.board,w.store) if w.home(p) and
           abs(p[0]-w.store[0])+abs(p[1]-w.store[1])==2]
    target=sorted(glade)[job["batch"]%len(glade)]
    trained=[]
    for _ in range(5):
        actions=[Action() for _ in w.positions]
        actions[donor]=walk(w,donor,w.store)
        actions[recipient]=walk(w,recipient,target)
        if w.positions[donor]==w.store:
            should_eat=job["batch"]%3==1
            if job.get("recipe")=="relay":
                should_eat=job["batch"]%3!=1
            tool="eat_store" if should_eat and w.satiety[donor]<44 and w.food>=2 else "pack"
            menu=w.tools(donor)
            if (tool,None) in menu:
                actions[donor]=Action(tool=menu.index((tool,None)))
        step(s,manual=actions)
        if w.rations[donor] and w.positions[recipient]==target:
            break
    famine=job.get("recipe")=="relay" and job["batch"]%3==0
    while w.tick<(78 if famine else 26) and not w.done:
        candidate=local_action(s,recipient,"TASK_PROPOSAL","food",donor) if not famine or w.starved[recipient] else None
        if candidate:
            break
        step(s,manual=[Action() for _ in w.positions])
    else:
        return trained
    prep=capture(s,recipient,job,("TASK_PROPOSAL",))
    if prep:
        trained.append(prep)
    # Keep the two parties in range during the controlled offer.
    options=w.dialogue.offers(w,recipient)
    j=next(i for i,p in enumerate(options) if p.kind=="TASK_PROPOSAL" and p.task=="food" and p.recipient==donor)
    actions=[Action() for _ in w.positions]
    actions[recipient]=Action(speak=j)
    step(s,manual=actions)
    acceptance=local_action(s,donor,"TASK_ACCEPT","food",recipient)
    if acceptance:
        captured=capture(s,donor,job,("TASK_ACCEPT","TASK_REJECT"))
        if captured:
            trained.append(captured)
        options=w.dialogue.offers(w,donor)
        j=next(i for i,p in enumerate(options) if p.kind=="TASK_ACCEPT" and p.task=="food" and p.recipient==recipient)
        actions=[Action() for _ in w.positions]
        actions[donor]=Action(speak=j)
        step(s,manual=actions)
    if not w.done:
        approached=capture(s,donor,job,("continue",))
        if approached:
            trained.append(approached)
    if job.get("recipe")=="relay" and acceptance:
        for _ in range(4):
            if w.rations[recipient] or w.done:
                break
            actions=[Action() for _ in w.positions]
            legal=w.tools(donor)
            tool=("give_food",recipient)
            actions[donor]=(Action(tool=legal.index(tool)) if tool in legal
                            else walk(w,donor,w.positions[recipient]))
            step(s,manual=actions)
    else:
        for _ in range(7):
            if w.rations[recipient] or w.done:
                break
            linked=local_action(s,donor,"continue","food",recipient)
            if not linked:
                break
            force_once(s,donor,linked)
    if not w.done and w.rations[recipient]:
        captured=capture(s,recipient,job,("eat_ration",))
        if captured:
            trained.append(captured)
    return trained


def escort_source(s,job):
    w=s.world
    rows=[]
    for _ in range(180):
        if w.done:
            return rows
        offers=[(i,p) for i in range(w.rules.population) if w.active(i) and w.has_key(i)
                for p in w.dialogue.offers(w,i) if p.kind=="TASK_PROPOSAL" and p.task=="escort"]
        if offers:
            carrier,p=offers[0]
            helper=p.recipient
            offer=capture(s,carrier,job,("TASK_PROPOSAL",))
            if offer:
                rows.append(offer)
            actions=[Action() for _ in w.positions]
            actions[carrier]=Action(speak=w.dialogue.offers(w,carrier).index(p))
            step(s,manual=actions)
            if w.active(helper) and w.active(carrier):
                reply=capture(s,helper,job,("TASK_ACCEPT","TASK_REJECT"))
                if reply:
                    rows.append(reply)
                accept=local_action(s,helper,"TASK_ACCEPT","escort",carrier)
                if accept:
                    speech=next(j for j,m in enumerate(w.dialogue.offers(w,helper))
                                if m.kind=="TASK_ACCEPT" and m.task=="escort" and m.recipient==carrier)
                    actions=[Action() for _ in w.positions]
                    actions[helper]=Action(speak=speech)
                    step(s,manual=actions)
                    if w.active(helper) and not w.done:
                        follow=capture(s,helper,job,("continue","TASK_CANCEL"))
                        if follow:
                            rows.append(follow)
            return rows
        step(s)
    return rows


def probe(job):
    s=new_session(job)
    w=s.world
    admin=controller(job["admin"])
    rows=[]
    if job["skill"]=="food":
        rows=food_source(s,job)
    elif job["skill"]=="escort" and job.get("recipe")=="targeted":
        rows=escort_source(s,job)
    else:
        if job["skill"]=="coordination":
            arm_continuation(s,"bounded")
        anchors=(0,8,30,70,112) if job["skill"]=="prepare" and job.get("recipe")=="targeted" else (3,13,31,55,86,112)
        for anchor in anchors:
            while not w.done and w.tick<anchor:
                step(s,admin)
            if w.done:
                break
            i=choose_actor(s,job)
            if i is None:
                continue
            row=capture(s,i,job)
            if row:
                rows.append(row)
            if job["skill"]=="escort" and row:
                proposal=next((c for c in row["candidates"] if c[0]=="TASK_PROPOSAL"),None)
                if proposal:
                    force_once(s,i,proposal,admin)
                    peer=proposal[3]
                    if w.active(peer):
                        reply=capture(s,peer,job,("TASK_ACCEPT","TASK_REJECT"))
                        if reply:
                            rows.append(reply)
                break
            if len(rows)>=2:
                break
    return dict(job=job,rules=asdict(w.rules),capabilities=w.capabilities,states=rows,
                ticks=w.tick+sum(b["ticks"] for row in rows for b in row["branches"]))
