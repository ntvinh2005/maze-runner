"""Focused recovery training and controlled economy evaluation for V5.2.1."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .v3 import atomic_save
from .v4_match import save
from .v4_world import manhattan
from .v5 import summarize
from .v5_world import Action
from .v52_agents import CHECKPOINT, load52
from .v52_bench import economy_control, one_tool, towards
from .v52_match import Session52, play, setup

FOCUSED = Path("artifacts/v521-training/recovery/best.pt")
TEAM = Path("artifacts/v521-training/team/best.pt")
CASES = {
    "exhausted": (0., 74., 7),
    "pantry": (75., 0., 5),
    "ration": (75., 0., 1),
    "sleep": (23., 74., 7),
    "assisted": (75., 0., 5),
}


class RecoveryTrial:
    """Build low-need states through versioned initial rules and legal actions."""

    def __init__(self, case, seed, config, model, *, collect=False, sampled=False):
        energy, satiety, food = CASES[case]
        self.case, self.model, self.collect, self.sampled = case, model, collect, sampled
        self.rules = setup(13 if seed % 2 else 17, "needs", capabilities=False, days=1, box_every=0,
                           initial_energy=energy, initial_satiety=satiety, initial_food=food,
                           track_needs=True, **config)
        self.session = Session52(self.rules, seed)
        w = self.session.world
        self.focus = w.positions.index(w.store) if case in ("pantry", "ration") else 0
        if case == "assisted":
            self.donor = w.positions.index(w.store)
            self.focus = next(i for i, p in enumerate(w.positions) if manhattan(p, w.store)==1)
        self.bed = min(w.beds, key=lambda q: manhattan(w.positions[self.focus], q))
        self.ready = case != "sleep"
        self.entries = []
        self.available, self.picked = Counter(), Counter()
        self.recovery = None
        self.event_cursor = 0

    def observe_recovery(self, w):
        if self.recovery is not None:
            return
        kind = "wake" if self.case == "sleep" else "recovered"
        event = next((e for e in w.events[self.event_cursor:]
                      if e["kind"] == kind and e.get("runner") == self.focus), None)
        if event is not None:
            self.recovery = event["tick"], w.distance[self.focus]
        self.event_cursor = len(w.events)

    def actions(self, w):
        self.observe_recovery(w)
        i, p = self.focus, w.positions[self.focus]
        batch = [Action() for _ in w.positions]
        if self.case == "ration" and w.tick == 0:
            batch[i] = one_tool(w, i, "pack")
            return batch
        if self.case == "assisted" and w.tick < 2:
            batch[self.donor] = (one_tool(w, self.donor, "pack") if w.tick == 0
                                 else one_tool(w, self.donor, "give_food", i))
        if not self.ready:
            self.ready = p == self.bed
            batch[i] = one_tool(w, i, "sleep") if self.ready else towards(w, i, self.bed)
            return batch
        if not w.active(i):
            return batch
        tools = w.tools(i)
        mind = self.session.minds[i]
        action, example, _ = mind.decide(w.local[i], w.dialogue.offers(w, i), tools, [], self.model, None,
                                         self.session.rng[i], collect=self.collect, sample=self.sampled)
        self.available.update({kind for kind, _ in tools})
        self.picked[tools[action.tool][0]] += 1
        if example is not None:
            self.entries.append(example)
        batch[i] = action
        return batch

    def score(self):
        w, i = self.session.world, self.focus
        self.observe_recovery(w)
        resumed = bool(self.recovery and w.distance[i] > self.recovery[1])
        return dict(success=resumed, resolved=self.recovery is not None, resumed=resumed, ticks=w.tick,
                    first_recovery=self.recovery[0] if self.recovery else None,
                    energy=w.energy[i], satiety=w.satiety[i],
                    available=dict(self.available), chosen=dict(self.picked))

    def run(self):
        w = self.session.world
        while not w.done and w.tick < 45:
            w.step5(self.actions(w))
        return self.score()


def matrix(model, config, seed, count):
    return {case: [RecoveryTrial(case, seed+j, config, model).run() for j in range(count)] for case in CASES}


def recovery_config(name):
    return dict(economy="legacy") if name == "legacy" else dict(economy="balanced", recovery_actions=name=="rebalanced")


def train_focused(args):
    if args.updates < 1 or args.count < 1:
        raise ValueError("Positive focused training budgets are required")
    from .v52 import optimize
    start = perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    options = recovery_config("rebalanced")
    model = load52(args.initial)
    # Preserve the pretrained navigation preferences during the recovery-only phase.
    for layer in (model.base.strategy, model.base.goal_delta, model.goal, model.value):
        layer.requires_grad_(False)
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=.0015)
    bank, history = [], []
    ticks = examples = 0
    args.out.mkdir(parents=True, exist_ok=True)
    for round_id in range(4):
        for case in CASES:
            for j in range(args.count):
                seed = 5_700_000+args.seed*100+round_id*20+j
                trial = RecoveryTrial(case, seed, options, None if round_id < 2 else model,
                                      collect=True, sampled=round_id >= 2)
                trial.run()
                ticks += trial.session.world.tick
                examples += len(trial.entries)
                bank.extend(trial.entries)
        work = [e for e in bank if e[7] != 0]
        # Sleeping/waking and departing a bed both compete with a valid no-op interaction.
        hold = [e for e in bank if e[7] == 0 and
                (e[2][-3] or np.any(e[3][e[4]:,-5]) or np.any(e[3][e[4]:,-3]))]
        for _ in range(args.updates):
            sampled = [work[j] for j in rng.integers(len(work), size=22)]
            sampled += [hold[j] for j in rng.integers(len(hold), size=30)]
            sampled += [bank[j] for j in rng.integers(len(bank), size=52)]
            loss = optimize(model, opt, sampled)
        val = matrix(model, options, 5_710_000, 4)
        row = dict(round=round_id+1, ticks=ticks, examples=examples, updates=(round_id+1)*args.updates,
                   seconds=perf_counter()-start, loss=loss,
                   validation={case: sum(r["success"] for r in results) for case, results in val.items()})
        history.append(row)
        payload = dict(version=52, model=model.state_dict(), selection=row)
        atomic_save(args.out/"last.pt", payload)
        total = sum(row["validation"].values())
        if total >= max((sum(h["validation"].values()) for h in history[:-1]), default=-1):
            atomic_save(args.out/"best.pt", payload)
        save(args.out/"run.json", dict(seed=args.seed, initial=str(args.initial), updates_per_round=args.updates,
                                     cases_per_round=args.count, validation_seed=5_710_000, history=history))
        print(row, flush=True)


def economy(count, days):
    groups = {}
    rules = setup(17, "farming", economy="balanced", box_every=0, days=days)
    for name, period, workers in (("none", 0, 0), ("part-time", 4, 1), ("regular", 2, 1), ("multiple", 2, 2)):
        rows = [play(rules, 5_730_000+j, control=economy_control(period, workers))[0] for j in range(count)]
        groups[name] = dict(summary=summarize(rows), rows=rows)
    return groups


def compare(count, seed, initial, candidate, presets):
    start = perf_counter()
    old = load52(initial)
    alternatives = [("legacy", old, "legacy"), ("balanced-rates", old, "rates")]
    if candidate is not None:
        alternatives.append(("retrained", load52(candidate), "rebalanced"))
    groups = {}
    for preset in presets:
        for name, model, profile in alternatives:
            rules = setup(17, preset, track_needs=True, **recovery_config(profile))
            rows = [play(rules, seed+j, "learned", model=model)[0] for j in range(count)]
            summary = summarize(rows)
            dusk = sum(row["sunset_samples"] for row in rows)
            for need in ("energy", "satiety"):
                summary[f"sunset_{need}"] = sum(row[f"sunset_{need}_total"] for row in rows)/dusk if dusk else None
            groups[f"{preset}/{name}"] = dict(rules=asdict(rules), summary=summary, rows=rows)
            print(preset, name, summary["wins"], summary["survived"], summary["recoveries"], flush=True)
    return dict(groups=groups, seconds=perf_counter()-start, seeds=list(range(seed, seed+count)),
                initial=str(initial), candidate=str(candidate) if candidate else None)


def expedition(seed, count):
    rules = setup(17, "light", economy="balanced", days=2)
    best = None
    for j in range(count):
        _, replay, _ = play(rules, seed+j, record=True)
        states = [replay["initial"], *(f["state"] for f in replay["frames"])]
        if len(states) <= rules.ticks+1:
            continue
        for e in replay["events"]:
            if e["kind"] != "return_before_dusk" or e["tick"] >= rules.daylight:
                continue
            i = e["runner"]
            own = [x for x in replay["events"] if x.get("runner")==i]
            slept = next((x for x in own if x["kind"]=="sleep" and rules.daylight<=x["tick"]<rules.ticks), None)
            ate = next((x for x in own if x["kind"]=="eat" and e["tick"]<=x["tick"]<rules.ticks+14), None)
            moves = sum(a["positions"][i]!=b["positions"][i]
                        for a,b in zip(states[rules.ticks:],states[rules.ticks+1:]))
            energy = states[rules.daylight]["energy"][i]
            day_moves = sum(a["positions"][i]!=b["positions"][i]
                            for a,b in zip(states[:rules.daylight],states[1:rules.daylight+1]))
            score = (slept is not None, moves>5, ate is not None, 40<=energy<=65, day_moves)
            detail = dict(runner=i, returned=e["tick"], ate=ate["tick"] if ate else None,
                          slept=slept["tick"] if slept else None, dusk_energy=energy,
                          dawn_energy=states[rules.ticks]["energy"][i], day_one_moves=day_moves,
                          day_two_moves=moves, seed=replay["seed"])
            if best is None or score>best[0]:
                best = (score,replay,detail)
            if all(score[:4]) and day_moves>=35:
                return replay,detail
    if best is None:
        raise ValueError("No return near dusk in the requested showcase seeds")
    return best[1],best[2]


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("train-recovery","audit-recovery","economy","showcase","compare"))
    p.add_argument("--initial", type=Path, default=CHECKPOINT)
    p.add_argument("--checkpoint", type=Path, default=FOCUSED)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--updates", type=int, default=45, help="Updates per focused round")
    p.add_argument("--seed", type=int, default=61)
    p.add_argument("--days", type=int, default=6)
    p.add_argument("--case", choices=(*CASES, "farm","expedition"), default="exhausted")
    p.add_argument("--candidate", type=Path)
    p.add_argument("--preset", action="append", choices=("farming","light","standard","strong-night"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.task == "train-recovery":
        train_focused(args)
    elif args.task == "economy":
        save(args.out, economy(args.count, args.days))
    elif args.task == "compare":
        save(args.out, compare(args.count, args.seed, args.initial, args.candidate,
                               args.preset or ("farming","standard","strong-night")))
    elif args.task == "audit-recovery":
        old = load52(args.initial)
        settings = [("legacy", old, "legacy"), ("rates-only", old, "rates"),
                    ("actions-only", old, "rebalanced"), ("focused", load52(args.checkpoint), "rebalanced")]
        groups = {name: matrix(net, recovery_config(profile), args.seed, args.count)
                  for name, net, profile in settings}
        save(args.out, dict(seeds=list(range(args.seed, args.seed+args.count)), groups=groups))
        for name, cases in groups.items():
            print(name, {k: sum(r["success"] for r in v) for k, v in cases.items()})
    elif args.case == "expedition":
        replay, detail = expedition(args.seed, args.count)
        save(args.out, replay)
        print(detail)
    elif args.case == "farm":
        row, data, _ = play(setup(17, "farming", economy="balanced", days=args.days, box_every=0), args.seed,
                            control=economy_control(4, 1), control_label="Part-time farm benchmark · scripted", record=True)
        save(args.out, data)
        print(row)
    else:
        trial = RecoveryTrial(args.case, args.seed, recovery_config("rebalanced"), load52(args.checkpoint))
        _, data, _ = play(trial.rules, args.seed, session=trial.session, control=trial.actions,
                          control_label="Learned recovery · controlled setup", record=True)
        save(args.out, data)
        print(trial.score())


if __name__ == "__main__":
    main()
