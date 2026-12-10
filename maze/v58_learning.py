"""Profits from actual outcomes in paired simulator continuations."""
from copy import deepcopy
from functools import lru_cache

import numpy as np

from .v4_layout import flood
from .v4_match import digest
from .v55 import actor_for
from .v56_navigation import Schedule
from .v57 import load_macro
from .v57_admin import controller_for, geometry_index, historical_index
from .v57_agents import BoundedScorer
from .v58 import Session58
from .v58_admin import candidate_rows
from .v58_agents import ValueMind
from .v58_world import setup58

HORIZONS=(12,32,64)


@lru_cache(maxsize=1)
def actor():
    return actor_for()


def step(session,admin=None,first=None,prepared=False):
    w=session.world
    if not prepared:
        w.advance_admin()
    if first is not None:
        legal,index=first
        w.edit(legal[index],legal)
    elif admin is not None and w.opportunity:
        legal=w.options()
        w.edit(legal[admin(w,legal,session.admin_rng)],legal)
    actions,_=session.actions(actor(),None,"learned","mimic",None,"heuristic")
    w.step5(actions)


def mission_gap(w):
    active=[i for i in range(len(w.positions)) if w.active(i)]
    if not active:
        return 0.
    end=flood(w.board,w.layout.exit)
    if w.opened:
        distance=np.mean([end.get(w.positions[i],2*w.rules.size) for i in active])
    else:
        keys=[]
        for key in w.ground_keys():
            starts=flood(w.board,key)
            keys.append(min(starts.get(w.positions[i],2*w.rules.size) for i in active)+end[key])
        keys.extend(end.get(w.positions[i],2*w.rules.size) for i in active if w.has_key(i))
        distance=min(keys,default=2*w.rules.size)
    return min(float(distance)/w.rules.size,4.)


def outcome(w,start,event_start):
    """The actor sees none of these team-wide labels."""
    n=len(w.positions)
    alive=sum(h>0 for h in w.health)
    escaped=sum(w.escaped)
    known=sum("exit" in w.discovered[i] or w.dialogue.exit_known(i) for i in range(n))
    events=w.events[event_start:]
    transfers={e["receiver"]:e["tick"] for e in events if e["kind"]=="give_food"}
    recovered={e["runner"] for e in events if e["kind"]=="recovered" and e["runner"] in transfers
               and e["tick"]>=transfers[e["runner"]]}
    actual_key=any("key" in d for d in w.discovered)
    holding=any(w.has_key(i) for i in range(n))
    resources=sum((.6*w.satiety[i]+.4*w.energy[i]+15*w.rations[i])/100 if w.active(i) else
                  float(w.escaped[i]) for i in range(n))/n
    # Completion is recorded for diagnostics, outside all four value targets.
    survival=1.1*alive/n+.75*(alive==n)+.25*sum(h/max_hp for h,max_hp in zip(w.health,w.max_health))/n
    mission=.13*actual_key+.19*holding+.8*w.opened+1.05*escaped/n+1.9*(escaped==n)-.065*mission_gap(w)
    assistance=.35*known/n+.2*len(recovered)/n+.15*resources
    frozen=(w.metrics["exhausted_ticks"]+w.metrics["hungry_ticks"]-start["frozen"])/n
    cost=-.14*(w.tick-start["tick"])/64-.18*min(1.,frozen/32)
    return [float(x) for x in (survival,mission,assistance,cost)]


def plan_branch(source,who,which,horizons):
    branch=deepcopy(source)
    w=branch.world
    start={"tick":w.tick,"frozen":w.metrics["exhausted_ticks"]+w.metrics["hungry_ticks"]}
    event_start=len(w.events)
    branch.minds[who].forced_index=which
    step(branch)
    branch.minds[who].forced_index=None
    values=[]
    for horizon in horizons:
        while not w.done and (horizon is None or w.tick-start["tick"]<horizon):
            step(branch)
        values.append(outcome(w,start,event_start))
    events=w.events[event_start:]
    return dict(values=values,ticks=w.tick-start["tick"],
                plans=sum(e["kind"]=="task_complete" for e in events),
                food=sum(e["kind"]=="give_food" for e in events),escaped=sum(w.escaped),
                alive=sum(h>0 for h in w.health),delivered=w.opened)


def source_plans(seed,preset):
    rules=setup58(preset,budget=6)
    s=Session58(rules,seed,"d0")
    schedule=Schedule.from_rules(rules)
    frozen=BoundedScorer(load_macro())
    s.minds=[ValueMind(schedule,fallback=frozen) for _ in s.minds]
    return s


def plan_probe(seed,preset):
    rng=np.random.default_rng([seed,580])
    s=source_plans(seed,preset)
    rows=[]
    elapsed=0
    anchors=(0,4+seed%6,16+seed%12,37+seed%13,69+seed%18)
    rare={"escort","evacuate","food"}
    for anchor in anchors:
        while not s.world.done and s.world.tick<anchor:
            step(s)
        if s.world.done:
            break
        preview=deepcopy(s)
        for mind in preview.minds:
            mind.capture=True
        preview.actions(actor(),None,"learned","mimic",None,"heuristic")
        available=[i for i,m in enumerate(preview.minds) if preview.world.active(i) and len(m.options_now)>1]
        if not available:
            continue
        interesting=[i for i in available if any(o.choice.task in rare for o in preview.minds[i].options_now)]
        who=int(rng.choice(interesting or available))
        mind=preview.minds[who]
        groups={}
        for j,opt in enumerate(mind.options_now):
            if j:
                groups.setdefault(opt.choice.action,[]).append(j)
        sampled=[int(rng.choice(ids)) for ids in groups.values()]
        extra=[j for j in range(1,len(mind.options_now)) if j not in sampled]
        if extra:
            sampled.extend(int(j) for j in rng.choice(extra,min(2,len(extra)),replace=False))
        sampled=[0,*sorted(sampled)]
        horizons=(*HORIZONS,None) if seed%15==0 and anchor>=16 else HORIZONS
        branches=[plan_branch(s,who,j,horizons) for j in sampled]
        elapsed+=sum(b["ticks"] for b in branches)
        rows.append(dict(tick=s.world.tick,runner=who,prefix=digest(s.world.snapshot()),
                         horizons=horizons,actions=[mind.options_now[j].choice.action for j in sampled],
                         tasks=[mind.options_now[j].choice.task for j in sampled],
                         features=mind.features_now[sampled].tolist(),branches=branches))
    return dict(seed=seed,preset=preset,ticks=s.world.tick+elapsed,states=rows)


def capture_one(s,i):
    preview=deepcopy(s)
    preview.minds[i].capture=True
    preview.actions(actor(),None,"learned","mimic",None,"heuristic")
    return preview.minds[i]


def select_skill(s,i,skill,purpose):
    mind=capture_one(s,i)
    sampled=[0,*[j for j,o in enumerate(mind.options_now) if o.choice.task==skill and
                  o.choice.action in purpose][:5]]
    if len(sampled)==1:
        return None
    horizons=(*HORIZONS,None) if s.world.seed%9==0 else HORIZONS
    return dict(tick=s.world.tick,runner=i,prefix=digest(s.world.snapshot()),
                horizons=horizons,actions=[mind.options_now[j].choice.action for j in sampled],
                tasks=[mind.options_now[j].choice.task for j in sampled],
                features=mind.features_now[sampled].tolist(),
                branches=[plan_branch(s,i,j,horizons) for j in sampled])


def skill_probe(seed,preset):
    """Reach a key escort or resource opportunity with the frozen independent policy."""
    s=source_plans(seed,preset)
    for m in s.minds:
        m.scorer=None
    w=s.world
    skill="escort" if seed%3 else "resource"
    chosen=None
    while not w.done and w.tick<min(w.rules.horizon,165):
        for i in range(w.rules.population):
            qualified=w.has_key(i) if skill=="escort" else (0<w.tick<23 and w.home(w.positions[i]))
            if not w.active(i) or not qualified:
                continue
            legal=w.dialogue.offers(w,i)
            proposal=next((j for j,p in enumerate(legal) if p.kind=="TASK_PROPOSAL" and p.task==skill),None)
            if proposal is not None:
                chosen=(i,proposal)
                break
        if chosen is not None:
            break
        step(s)
    if chosen is None:
        return dict(seed=seed,preset=preset,skill=skill,states=[],ticks=w.tick)
    i,address=chosen
    for m in s.minds:
        m.scorer=BoundedScorer(load_macro())
    row=select_skill(s,i,skill,("TASK_PROPOSAL",))
    rows=[] if row is None else [row]
    # A separate genuine proposal in the prefix makes both acceptance and rejection legal.
    before=w.tick
    preview=capture_one(s,i)
    option=next(j for j,o in enumerate(preview.options_now) if o.choice.speak==address)
    recipient=preview.options_now[option].choice.peer
    s.minds[i].forced_index=option
    step(s)
    s.minds[i].forced_index=None
    while not w.done and w.tick<=before+6 and w.active(recipient):
        if any(p.kind=="TASK_ACCEPT" and p.task==skill for p in w.dialogue.offers(w,recipient)):
            reply=select_skill(s,recipient,skill,("TASK_ACCEPT","TASK_REJECT"))
            if reply:
                rows.append(reply)
            break
        step(s)
    return dict(seed=seed,preset=preset,skill=skill,states=rows,
                ticks=w.tick+sum(b["ticks"] for r in rows for b in r["branches"]))


def admin_score(w,origin):
    full=float(w.done and all(w.escaped))
    # At a truncated horizon, completed escapes and actual unlocks inform delay;
    # preventing full escape only counts once the simulator has finished.
    return (-1.65*full-.5*sum(w.escaped)/len(w.positions)-.28*w.opened+
            .13*(w.tick-origin)/w.rules.horizon-(w.rules.budget-w.budget)*w.rules.edit_cost)


def admin_probe(seed):
    rng=np.random.default_rng([seed,581])
    preset="farming" if seed%5 else "light"
    budget=(3,6,8)[seed%3]
    runner=("d0","d2")[seed%2]
    rules=setup58(preset,budget=budget)
    s=Session58(rules,seed,runner)
    w=s.world
    requested=(0,28,rules.daylight,rules.ticks)[seed%4]
    timed_controller=controller_for("timed57")
    while not w.done and w.tick<requested:
        prior=timed_controller if seed%3==0 and w.tick<=requested-rules.edit_interval else None
        step(s,prior)
    if w.done or not w.opportunity:
        return dict(seed=seed,eligible=False,ticks=w.tick,stage=requested)
    legal=w.options()
    if len(legal)<2:
        return dict(seed=seed,eligible=False,ticks=w.tick,stage=requested)
    design,timed=candidate_rows(w,legal)
    named=dict(timed=int(timed.argmax()),static=0,geometry=geometry_index(design),
               random=int(rng.integers(len(legal))))
    if seed%4==0:
        named["historical"]=historical_index(w,legal)
    remaining=[j for j in range(1,len(legal)) if j not in named.values()]
    choices=sorted(set(named.values()) | set(int(j) for j in rng.choice(
        remaining,min(3,len(remaining)),replace=False)))
    outcomes=[]
    start=w.tick
    ticks=start
    for j in choices:
        branch=deepcopy(s)
        site=branch.world
        first=len(site.events)
        step(branch,first=(legal,j))
        horizon=site.rules.horizon if seed%11==0 else start+64
        while not site.done and site.tick<horizon:
            step(branch,timed_controller)
        ticks+=site.tick-start
        events=site.events[first:]
        outcomes.append(dict(value=admin_score(site,start),escaped=sum(site.escaped),
                             actual=sum(e["kind"]=="shift" for e in events),
                             cancelled=sum(e["kind"]=="shift_cancelled" for e in events),
                             later_warnings=sum(e["kind"]=="shift_warning" and e["tick"]>start for e in events),
                             first_executed=any(e["kind"]=="shift" and e["tick"]==start+rules.warning_ticks
                                                for e in events),terminal=site.done,ticks=site.tick-start))
    return dict(seed=seed,eligible=True,preset=preset,runner=runner,budget=budget,stage=requested,
                ticks=ticks,prefix=digest(w.snapshot()),named={key:choices.index(j) for key,j in named.items()},
                features=design[choices].tolist(),timed=timed[choices].tolist(),outcomes=outcomes)
