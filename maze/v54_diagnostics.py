"""Selective imitation, matched cooperation, and multi-faction diagnostics."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .v4_agents import KINDS
from .v4_match import save
from .v4_layout import earliest
from .v5_bench import information_fixture
from .v5_world import Action
from .v521 import TEAM, matrix, recovery_config
from .v52 import batch
from .v52_agents import GOALS, load52
from .v52_match import Session52, play, setup
from .v53 import init_worker
from .v53_cases import guardian_fixture
from .v54 import TRAINING, evaluate, field_rules, load_actor, metrics, run
from .v54_learning import divergence, terminal_warden
from .v54_strategy import MODES, Mind54

HERE = Path("artifacts/v53-training")


def name(row):
    if row[:len(KINDS)].max():
        return KINDS[int(row[:len(KINDS)].argmax())]
    return GOALS[int(row[16:16+len(GOALS)].argmax())]


def unpack(buffer):
    return [[tuple(x.numpy() if isinstance(x,torch.Tensor) else x for x in entry) for entry in group]
            for group in buffer]


def bank_stats(groups):
    out = []
    for group in groups:
        goals = Counter(name(e[0][e[5]]) for e in group)
        out.append(dict(n=len(group),goals=dict(goals),recovery=sum(bool(e[2][-5] or e[2][-4]) for e in group),
                        assist=sum(name(e[0][e[5]]) in ("deliver_food","team") for e in group)))
    return out


def agreement(models, entries):
    total = {label:Counter() for label in models}
    for start in range(0,len(entries),256):
        data = entries[start:start+256]
        (g,s,x,o,gm,om),split,speech = batch(data)
        with torch.inference_mode():
            predictions = {}
            for label,model in models.items():
                gl,_ = model.goals(g,s,x,gm)
                ol = model.options(o,s,x,om)
                predictions[label] = (gl.argmax(-1),ol.masked_fill(~speech,-torch.inf).argmax(-1),
                                      ol.masked_fill(speech,-torch.inf).argmax(-1)-split)
            for label,heads in predictions.items():
                for k,head,original in zip(("goal","speech","tool"),heads,predictions["champion"]):
                    target = torch.tensor([e[5+("goal","speech","tool").index(k)] for e in data])
                    total[label][k+"_teacher"] += int((head==target).sum())
                    total[label][k+"_champion"] += int((head==original).sum())
                mix = Counter(name(e[0][j]) for e,j in zip(data,heads[0].tolist()))
                total[label].update({"choice_"+g:count for g,count in mix.items()})
    return total


def imitation(args):
    begin = perf_counter()
    baseline = load52(TEAM)
    old = load52(HERE/"loyal-imitation/best.pt")
    ppo = load52(HERE/"loyal-ppo/best.pt")
    state = torch.load(HERE/"loyal-imitation/last.pt",weights_only=True,map_location="cpu")
    groups = unpack(state["buffer"])
    demos = []
    for seed in range(args.seed,args.seed+min(8,args.count)):
        _,_,items = play(field_rules("strong-night"),seed,"learned",model=baseline,collect=True,
                         frugal_teacher=True)
        demos.extend(e for j,(_,e) in enumerate(items) if j%9==0)
    retain = [e for group in groups for e in group if bool(e[2][-5] or e[2][-4])]
    if not retain:
        retain = [e for group in groups for e in group if name(e[0][e[5]]) in ("eat","rest","sleep")]
    selective = load52(TEAM)
    selective.requires_grad_(False)
    selective.option.requires_grad_(True)
    opt = torch.optim.Adam(selective.option.parameters(),lr=4e-5)
    rng = np.random.default_rng(54)
    losses = []
    for _ in range(30):
        samples = [retain[i] for i in rng.integers(len(retain),size=48)]
        samples.extend(demos[i] for i in rng.integers(len(demos),size=80))
        (_,s,x,o,_,om),split,speech = batch(samples)
        logits = selective.options(o,s,x,om)
        tool_mask = om & ~speech
        with torch.no_grad():
            historical = baseline.options(o,s,x,om)
        target = split+torch.tensor([e[7] for e in samples])
        loss = (F.cross_entropy(logits.masked_fill(~tool_mask,-torch.inf),target)
                + .7*divergence(logits,historical,tool_mask).mean()
                + .7*divergence(logits,historical,speech).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    contenders = dict(champion=baseline,imitated=old,ppo=ppo,selective=selective)
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        outcomes = {}
        for label,model in [*contenders.items(),("teacher",None)]:
            rows = evaluate(pool,model,"a0",field_rules("strong-night"),
                            range(args.seed+500,args.seed+500+args.count),compare="teacher")
            outcomes[label] = dict(summary=metrics(rows),rows=rows)
            print(label,outcomes[label]["summary"]["wins"],flush=True)
        rows = evaluate(pool,baseline,"a0",field_rules("strong-night"),
                        range(args.seed+500,args.seed+500+args.count),compare="sampled")
        outcomes["champion_sampled"] = dict(summary=metrics(rows),rows=rows)
    save(args.out,dict(bank=bank_stats(groups),agreement=agreement(contenders,demos),n_states=len(demos),
                       selective_updates=len(losses),selective_loss=losses,groups=outcomes,
                       seconds=perf_counter()-begin))


def recovery(actor, variant):
    if variant in ("a0","a1"):
        groups = matrix(actor,recovery_config("rebalanced"),5_720_000,8)
    else:
        # The fixture drives actions through the same per-character state as match play.
        from .v521 import CASES, RecoveryTrial
        groups = {}
        for case in CASES:
            groups[case] = []
            for j in range(8):
                trial = RecoveryTrial(case,5_720_000+j,recovery_config("rebalanced"),actor)
                trial.session.minds = [Mind54(variant) for _ in trial.session.minds]
                groups[case].append(trial.run())
    return {case:sum(row["success"] for row in trials) for case,trials in groups.items()}


def scout_trial(seed, actor, variant):
    rules = setup(17,"farming",economy="balanced",days=2)
    item = information_fixture(seed,Session52(rules,seed).world)
    if item is None:
        return None
    world,receiver,scout = item
    offers = world.dialogue.offers(world,scout)
    mind = Mind54(variant)
    rng = np.random.default_rng(seed)
    observed,*_ = mind.decide(world.local[scout],offers,world.tools(scout),[],actor,None,rng)
    kind = offers[observed.speak].kind
    result = dict(seed=seed,message=kind)
    for condition in ("as_chosen","muted"):
        w = deepcopy(world)
        mind = Mind54(variant)
        rng = np.random.default_rng(seed+1)
        actions = [Action() for _ in w.positions]
        if condition=="as_chosen":
            actions[scout] = Action(speak=observed.speak)
        w.step5(actions)
        first = None
        for _ in range(9):
            actions = [Action() for _ in w.positions]
            action,*_ = mind.decide(w.local[receiver],w.dialogue.offers(w,receiver),
                                    w.tools(receiver),[],actor,None,rng)
            first = action.move if first is None else first
            actions[receiver] = action
            w.step5(actions)
            if w.has_key(receiver):
                break
        result[condition] = dict(acquired=w.has_key(receiver),first=first,ticks=w.tick)
    return result


def guardian_trial(seed, actor, variant):
    item = guardian_fixture(seed)
    if item is None:
        return None
    w,guard,protected = item
    tools = w.tools(guard)
    move,*_ = Mind54(variant).decide(w.local[guard],w.dialogue.offers(w,guard),tools,[],actor,None,
                                    np.random.default_rng(seed))
    chosen = tools[move.tool][0]
    row = dict(seed=seed,chosen=chosen)
    for label in ("chosen","control"):
        clone = deepcopy(w)
        actions=[Action() for _ in clone.positions]
        if label=="chosen" and chosen=="hold":
            actions[guard]=Action(tool=move.tool)
        clone.step5(actions)
        row[label+"_hit"] = clone.health[protected]<w.health[protected]
    return row


def collect_trials(fn, seed, count, actor, mode):
    rows = []
    for i in range(count*12):
        row = fn(seed+i,actor,mode)
        if row is not None:
            rows.append(row)
        if len(rows)==count:
            break
    return rows


def cooperation(args):
    output = {}
    for mode in MODES:
        path=TRAINING/mode/"best.pt"
        if mode!="a0" and not path.is_file():
            continue
        model=load_actor(mode,None if mode=="a0" else path)
        scout = collect_trials(scout_trial,args.seed,args.count,model,mode)
        guard = collect_trials(guardian_trial,args.seed,args.count,model,mode)
        output[mode] = dict(scout=scout,guardian=guard,recovery=recovery(model,mode),
                            key_reports=sum(row["message"]=="KEY_FOUND" for row in scout),
                            scout_benefits=sum(row["as_chosen"]["acquired"] and not row["muted"]["acquired"]
                                               for row in scout),
                            scout_muted_wins=sum(row["muted"]["acquired"] for row in scout),
                            scout_chosen_wins=sum(row["as_chosen"]["acquired"] for row in scout),
                            guardian_holds=sum(row["chosen"]=="hold" for row in guard),
                            guardian_benefits=sum(row["control_hit"] and not row["chosen_hit"] for row in guard))
        print(mode, {k:v for k,v in output[mode].items() if not isinstance(v,list)},flush=True)
    save(args.out,output)


def hidden(args):
    source = Path("artifacts/v53/metrics/warden-heldout.json")
    groups = json.loads(source.read_text(encoding="utf-8"))["groups"]
    output = {}
    for label,group in groups.items():
        rows = group["rows"]
        output[label] = dict(n=len(rows),alive=sum(row["all_alive"] for row in rows),
                             no_escape=sum(row["no_escape"] for row in rows),
                             alive_without_escape=sum(row["all_alive"] and row["no_escape"] for row in rows),
                             joint=sum(row["saboteur_win"] for row in rows),
                             formal_exposure=sum(row["exposed"] for row in rows),
                             correct=sum(row["correct_votes"] for row in rows),
                             false=sum(row["false_votes"] for row in rows),
                             mean_terminal=float(np.mean([terminal_warden(r) for r in rows])),
                             escapes=dict(Counter(r["escaped"] for r in rows)))
    save(args.out,dict(source=str(source),groups=output))
    print(output,flush=True)


def distances(args):
    groups = {}
    for size in (17,25,31):
        rules = field_rules("strong-night",size)
        rows = []
        for seed in range(args.seed,args.seed+args.count):
            w=Session52(rules,seed).world
            key,exit_at,home=w.layout.key,w.layout.exit,(size//2,)*2
            def distance(start,tick,goal):
                return earliest(w.board,start,tick,rules,w.gate_edges,goal)[0][goal]
            key_at=min(distance(p,0,key) for p in w.positions)
            unlock=distance(key,key_at,exit_at)
            dusk_return=distance(key,key_at,home)
            late=distance(key,rules.daylight-3,home)
            rows.append(dict(seed=seed,spawn_to_key=key_at,key_to_exit=unlock-key_at,
                             key_delivery=unlock,key_and_return=dusk_return,
                             return_with_three_ticks=late-(rules.daylight-3),
                             custody_slack=rules.custody-(unlock-key_at),
                             before_dusk=dusk_return<=rules.daylight,
                             walkable=int(w.board.sum()),daylight=rules.daylight,
                             horizon=rules.horizon))
        groups[str(size)]=dict(rows=rows,means={k:float(np.mean([r[k] for r in rows]))
                                               for k in rows[0] if k!="seed"})
    save(args.out,dict(groups=groups,reference="Timed geometry, omniscient shortest walks; no creatures or needs"))


def paired(args):
    data=json.loads(args.source.read_text(encoding="utf-8"))["groups"]
    rng=np.random.default_rng(54)
    groups={}
    for label,value in data.items():
        if label.startswith("a0/"):
            continue
        key="a0/"+label.split("/",1)[1]
        baseline={r["seed"]:r for r in data[key]["rows"]}
        rows=value["rows"]
        n=len(rows)
        indexes=rng.integers(n,size=(5000,n))
        stats={}
        for metric in ("success","escaped","survived","key_delivery"):
            delta=np.array([float(r[metric])-float(baseline[r["seed"]][metric]) for r in rows])
            boot=delta[indexes].mean(1)
            stats[metric]=dict(delta=float(delta.mean()),low=float(np.quantile(boot,.025)),
                               high=float(np.quantile(boot,.975)),improved=int((delta>0).sum()),
                               worsened=int((delta<0).sum()))
        groups[label]=dict(n=n,**stats)
    save(args.out,dict(source=str(args.source),groups=groups))


def natural(args):
    started=perf_counter()
    groups={}
    actor=load_actor("a0")
    variations={"full":{}, "silence":{"communication":False}, "no-specialists":{"capabilities":False}}
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for name,options in variations.items():
            rules=setup(17,"strong-night",economy="balanced",**options)
            rows=evaluate(pool,actor,"a0",rules,range(args.seed,args.seed+args.count))
            groups[name]=dict(metrics=metrics(rows),rows=rows)
    save(args.out,dict(groups=groups,seconds=perf_counter()-started))


def warden_match(job):
    seed,policy=job
    if not hasattr(warden_match,"actors"):
        warden_match.actors=(load_actor("a0"),load52(HERE/"warden/best.pt"))
    actor,warden=warden_match.actors
    mode="specialized" if policy=="all-loyal" else "hidden"
    rules=setup(17,"light",economy="balanced",mode=mode,access_keys=2)
    row,_,_=run(rules,seed,"a0",actor,warden="mimic" if policy=="all-loyal" else policy,warden_model=warden)
    return row


def warden_fresh(args):
    groups={}
    configs=("mimic","passive","random","scripted","learned","all-loyal")
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for policy in configs:
            rows=list(pool.map(warden_match,[(seed,policy) for seed in range(args.seed,args.seed+args.count)]))
            groups[policy]=dict(rows=rows,metrics=metrics(rows),
                                alive_without_escape=sum(r["all_alive"] and r["no_escape"] for r in rows),
                                joint=sum(r["saboteur_win"] for r in rows))
    save(args.out,dict(groups=groups))


def map_controls(args):
    variants=(("unlocked-interaction", "navigation", {}),
              ("needs", "needs", {}),
              ("needs-extended-lease", "needs", {"custody":64}))
    observer=load_actor("a0")
    groups={}
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        for name,preset,changes in variants:
            rules=setup(31,preset,economy="balanced",explicit_unlock=True,**changes)
            rows=evaluate(pool,observer,"a0",rules,range(args.seed,args.seed+args.count))
            groups[name]=dict(metrics=metrics(rows),rows=rows)
    save(args.out,dict(groups=groups))


def main():
    init_worker()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("imitation","cooperation","hidden","distances","paired","natural",
                                      "warden_fresh","map_controls"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--count",type=int,default=16)
    parser.add_argument("--seed",type=int,default=5_842_000)
    parser.add_argument("--source",type=Path,default=Path("artifacts/v54/metrics/final-paired.json"))
    args=parser.parse_args()
    globals()[args.task](args)


if __name__=="__main__":
    main()
