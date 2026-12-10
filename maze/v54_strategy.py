"""Actor-side goal commitment and independent, legal recurrent state."""
from collections import Counter
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from .strategic import Goal
from .v4_agents import translate
from .v5_agents import select
from .v52_agents import GWIDTH, XWIDTH, Mind52, Policy52
from .v52_match import Session52

MODES = ("a0", "a1", "a2", "a3")
HIDDEN = 64
COMMIT_TICKS = 7
SIGNIFICANT = {"KEY_FOUND", "EXIT_FOUND", "FOOD_REQUEST", "REQUEST_HELP", "ROUTE_BLOCKED"}


class Policy54(Policy52):
    def __init__(self, recurrent=False):
        super().__init__(transfer=False)
        self.recurrent = recurrent
        if recurrent:
            self.memory = nn.GRUCell(21 + XWIDTH, HIDDEN)
            self.prior = nn.Linear(HIDDEN, 32)
            self.candidate = nn.Linear(GWIDTH, 32)
            nn.init.zeros_(self.prior.weight)
            nn.init.zeros_(self.prior.bias)

    def advance(self, state, extra, hidden):
        return self.memory(torch.cat((state, extra), -1), hidden) if self.recurrent else None

    def strategic_logits(self, rows, state, extra, mask, hidden):
        logits, value = self.goals(rows, state, extra, mask)
        if self.recurrent:
            logits = logits + (self.candidate(rows) * self.prior(hidden).unsqueeze(-2)).sum(-1) / 32**.5
        return logits.masked_fill(~mask, -torch.inf), value


def token(goal):
    return (goal.kind, goal.target if goal.kind not in ("rest", "wait") else None)


def anchor_legal(v):
    n = v["needs"]
    return bool(n and (n["exhausted"] or n["starved"]))


class Mind54(Mind52):
    def __init__(self, variant, diagnostics=False):
        super().__init__()
        self.variant = variant
        self.commit = variant in ("a2", "a3")
        self.diagnostics = diagnostics
        self.tick_stats = Counter()
        self.goal_mix = Counter()
        self.tools_mix = Counter()
        self.reference_mix = Counter()
        self.last_goal = None
        self.previous_context = None
        self.started = -1
        self.keep = None
        self.reason = None
        self.hidden = torch.zeros(HIDDEN) if variant == "a3" else None
        self.sampled = None
        self.frame = None

    def prepare_goals(self, v, goals, risk):
        old = self.last_goal
        current = (bool(v["threats"]), v["night"], anchor_legal(v), v["health"], v["held"], v["acquired"],
                   v["unlocked"])
        last = self.previous_context
        self.previous_context = current
        self.keep = None
        self.valid_previous = False
        if old is None:
            self.reason = "initial"
            return goals
        if old.target == self.position:
            self.tick_stats["completed_" + old.kind] += bool(old.route)
            self.reason = "arrived"
            return goals
        same = next((i for i,g in enumerate(goals) if token(g) == token(old) and g.route), None)
        # A still-visible frontier can fall outside the bounded candidate shortlist.
        if same is None and old.kind in ("frontier", "glade") and not current[2]:
            old_cell = self.cells.get(old.target)
            if old_cell and not old_cell.wall and not v["climbing"] and (
                    old.kind == "glade" or any(q not in self.cells for q in self.neighbors(old.target))):
                parents, costs = self.path_tree(risk, v)
                if old.target in parents:
                    self.valid_previous = True
                    if self.commit:
                        route = self.path(old.target, parents)
                        same = len(goals)
                        goals = [*goals, Goal(old.kind, old.target, route, costs[old.target],
                                              sum(risk.get(p, 0) for p in route), old.stale)]
        self.valid_previous |= same is not None
        blocked = any(self.cells.get(p) and self.cells[p].wall for p in old.route)
        if current[0] and not last[0] or current[3] < last[3]:
            self.reason = "danger"
        elif current[2] and not last[2]:
            self.reason = "critical-needs"
        elif blocked:
            self.reason = "blocked"
        elif current[1] != last[1]:
            self.reason = "gate-phase"
        elif current[4:] != last[4:] or any(msg["type"] in SIGNIFICANT for msg in v["social"]):
            self.reason = "new-information"
        elif same is None:
            self.reason = "unavailable"
        elif v["tick"] - self.started >= COMMIT_TICKS:
            self.reason = "timeout"
        else:
            self.reason = "continue"
            self.keep = same if self.commit else None
        return goals

    @staticmethod
    def neighbors(p):
        y, x = p
        return ((y-1, x), (y+1, x), (y, x-1), (y, x+1))

    def goal_distribution(self, model, rows, state, extra):
        self.before = self.hidden
        rows, state, extra = map(torch.from_numpy, (rows, state, extra))
        mask = torch.ones(len(rows), dtype=torch.bool)
        if not isinstance(model, Policy54):
            return model.goals(rows, state, extra, mask)
        self.hidden = model.advance(state, extra, self.hidden)
        return model.strategic_logits(rows, state, extra, mask, self.hidden)

    def select_goal(self, v, goals, logits, rng, sample):
        return select(logits, rng, sample) if self.keep is None else self.keep

    def decision_observed(self, v, goals, goal, move, boost, tool, message, entry, goal_logits, option_logits, sample):
        prior = self.last_goal
        changed = prior is not None and token(prior) != token(goal)
        if self.keep is None:
            self.started = v["tick"]
        self.last_goal = goal
        audit = self.tick_stats
        audit["active"] += 1
        audit["decisions"] += self.keep is None
        audit["switches"] += changed
        audit["valid_abandoned"] += changed and self.valid_previous
        audit["glade_abandoned"] += changed and self.valid_previous and prior.kind == "glade"
        audit["delivery_interrupted"] += changed and self.valid_previous and prior.kind == "exit" and v["held"]
        audit["walk"] += int(bool(move)) + int(bool(boost))
        audit["exploration_ticks"] += goal.kind == "frontier"
        n = v["needs"]
        stock = self.resources.get("store")
        audit["farm_abundant"] += bool(stock and stock[1] >= 8 and goal.kind in ("plant", "tend", "harvest"))
        activity = n["activity"] if n else "awake"
        audit["wake_after_rest"] += tool[0] == "wake" and activity in ("rest", "sleep")
        audit["short_rest_wake"] += (tool[0] == "wake" and activity in ("rest", "sleep")
                                     and v["tick"] - getattr(self, "last_rest", -10) <= 3)
        if tool[0] in ("rest", "sleep") and activity == "awake":
            self.last_rest = v["tick"]
        self.goal_mix[goal.kind] += 1
        self.tools_mix[tool[0]] += 1
        if entry is not None and entry[5] is not None:
            reference = goals[entry[5]]
            self.reference_mix[reference.kind] += 1
            audit["teacher_agreement"] += entry[5] == entry[8]
            audit["teacher_examples"] += 1
        if self.diagnostics:
            confidence = None if goal_logits is None else float(goal_logits.softmax(-1)[goals.index(goal)])
            self.frame = dict(kind=goal.kind, target=translate(goal.target, self.origin), length=len(goal.route),
                              decision=self.keep is None, reason=self.reason, probability=confidence)
        self.sampled = None
        if sample and entry is not None and goal_logits is not None:
            split = entry[4]
            goals_lp = goal_logits.log_softmax(-1)
            speech_lp = option_logits[:split].log_softmax(-1)
            tool_lp = option_logits[split:].log_softmax(-1)
            goal_lp = float(goals_lp[entry[8]])
            tactical_lp = float(speech_lp[entry[9]]) + (float(tool_lp[entry[10]]) if entry[11] else 0.)
            self.sampled = (entry, self.keep is None, goal_lp, tactical_lp,
                            None if self.before is None else self.before.numpy().copy())


def critic_input(w):
    """Training-only team snapshot. This array never enters an actor."""
    n = len(w.positions)
    return np.asarray([w.tick/w.rules.horizon, w.rules.size/31, w.night,
                       w.opened, sum(w.escaped)/n, sum(h > 0 for h in w.health)/n,
                       sum(w.health)/(3*n), sum(w.satiety)/(100*n), sum(w.energy)/(100*n),
                       sum(w.home(p) for p in w.positions)/n, len(w.creatures)/8,
                       w.food/12, sum("key" in d for d in w.discovered)/n,
                       sum("exit" in d for d in w.discovered)/n], np.float32)


class Session54(Session52):
    def __init__(self, rules, seed, variant, *, learning=False, frames=False, mimic=False):
        super().__init__(rules, seed)
        self.minds = [Mind54(variant, frames) if mimic or i != self.world.saboteur else Mind52()
                      for i in range(rules.population)]
        self.learning = learning
        self.frames = [] if frames else None
        self.samples = []
        self.central = []

    def actions(self, *args, **kwargs):
        world = self.world
        active = [world.active(i) for i in range(len(self.minds))]
        if self.learning:
            self.central.append(critic_input(world))
        result = super().actions(*args, **kwargs)
        if self.learning:
            self.samples.extend((world.tick, i, mind.sampled) for i, mind in enumerate(self.minds)
                                if active[i] and isinstance(mind, Mind54) and mind.sampled is not None)
        if self.frames is not None:
            self.frames.append([getattr(m, "frame", None) if active[i] else None for i,m in enumerate(self.minds)])
        return result

    def audit(self):
        fields = ("tick_stats", "goal_mix", "tools_mix", "reference_mix")
        return {field: dict(sum((getattr(mind, field, Counter()) for mind in self.minds), Counter()))
                for field in fields}
