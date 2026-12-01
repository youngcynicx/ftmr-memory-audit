"""Declared two-door dynamics and a shared finite task planner."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json

from bmm_ranking_observer import ROOT, digest, git_bytes


PLAN = "projects/bayesian-memory-maze/specs/ftmr-v4-dynamics.json"
FREEZE = "a4fe5a2d8a5f7a29e749bba1ae53902ad68e2ab6"
BASE = "dd654f5"
DOORS = ("N", "E")
STATES = tuple(product((0, 1), repeat=3))  # global rule, north jam, east jam
STATE_NAMES = tuple("".join(map(str, state)) for state in STATES)
ACTION_COST = {"attempt": 1, "probe_other": 1, "lock_test": 1, "rule_audit": 2, "revise": 1, "stop": 0}
OBSERVED = ("attempt", "probe_other", "lock_test", "rule_audit")
METHODS = ("r5_weighted", "recency", "cusum", "static_bayes", "dynamic")


def registered():
    raw = git_bytes(FREEZE, PLAN)
    if raw != (ROOT / PLAN).read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("Working design differs from the registered design")
    doc = json.loads(raw)
    if doc["model_requests"] or doc["actions"] != ACTION_COST or doc["methods"] != list(METHODS):
        raise ValueError("Declared execution differs from the frozen protocol")
    if len(doc["task_doors"]) != 12 or set(doc["task_doors"]) != set(DOORS):
        raise ValueError("Expected twelve registered two-door tasks")
    return doc, digest(raw)


def other(door):
    return "E" if door == "N" else "N"


@dataclass(frozen=True)
class Observation:
    evidence_id: str
    tick: int
    door: str
    action: str
    memory_mode: int
    result: int

    @property
    def source(self):
        if self.action == "rule_audit":
            return "rule_register"
        if self.action == "probe_other":
            return f"door_{other(self.door)}"
        return f"door_{self.door}"


class Model:
    def __init__(self, profile, *, exact=False):
        self.one = F(1) if exact else 1.0
        self.zero = self.one - 1
        number = (lambda n: F(n, 100)) if exact else (lambda n: n / 100)
        enter_z = number(profile["rule_enter"])
        stay_z = 1 - number(profile["rule_revert"])
        enter_j, stay_j = (number(profile[x]) for x in ("jam_enter", "jam_stay"))
        success = tuple(map(number, profile["attempt_success"]))
        sensitivity, false_alarm, audit = (number(profile[x]) for x in
                                           ("lock_sensitivity", "lock_false_alarm", "audit_accuracy"))
        self.transition = tuple(self.state_row((stay_z if z else enter_z, stay_j if n else enter_j,
                                                stay_j if e else enter_j)) for z, n, e in STATES)
        self.ones = {}
        for door, mem in product(DOORS, (0, 1)):
            def attempt_vector(target):
                return tuple(success[2 * (z != mem) + (n if target == "N" else e)] for z, n, e in STATES)
            self.ones["attempt", door, mem] = attempt_vector(door)
            self.ones["probe_other", door, mem] = attempt_vector(other(door))
            self.ones["lock_test", door, mem] = tuple(sensitivity if state[1 + (door == "E")] else false_alarm for state in STATES)
            self.ones["rule_audit", door, mem] = tuple(audit if z else 1 - audit for z, _, _ in STATES)
        self.initial = (self.one, *(self.zero for _ in range(len(STATES) - 1)))
        self.first = self.predict(self.initial)

    def state_row(self, positive):
        a, b, c = positive
        return tuple((a if z else 1 - a) * (b if n else 1 - b) * (c if e else 1 - c) for z, n, e in STATES)

    def predict(self, belief):
        return tuple(sum(w * row[i] for w, row in zip(belief, self.transition)) for i in range(len(STATES)))

    def likelihood(self, event):
        ones = self.ones[event.action, event.door, event.memory_mode]
        return ones if event.result else tuple(1 - value for value in ones)

    def condition(self, belief, event):
        posterior = tuple(p * q for p, q in zip(belief, self.likelihood(event)))
        return normalize(posterior)


def normalize(values):
    total = sum(values)
    if total <= 0:
        raise ValueError("Public evidence has zero support under the declared model")
    return tuple(w / total for w in values)


def marginal(belief, bit):
    return sum(w for state, w in zip(STATES, belief) if state[bit])


@dataclass(frozen=True)
class PublicTask:
    door: str
    budget: int
    memory_mode: int
    used_cheap: bool = False
    audit_report: int = -1
    revised: bool = False

    def legal(self):
        actions = []
        if self.budget:
            actions.append("attempt")
            if not self.used_cheap:
                actions.extend(("probe_other", "lock_test"))
            if self.budget >= 2 and self.audit_report == -1:
                actions.append("rule_audit")
            if self.audit_report not in (-1, self.memory_mode) and not self.revised:
                actions.append("revise")
        return (*actions, "stop")

    def after(self, action, result=-1):
        if action not in self.legal():
            raise ValueError(f"Illegal public action {action!r} at {self}")
        remaining = self.budget - ACTION_COST[action]
        if action == "revise":
            return replace(self, budget=remaining, memory_mode=self.audit_report, revised=True)
        if action == "rule_audit":
            if result not in (0, 1):
                raise ValueError("Rule audit requires a binary observation")
            return replace(self, budget=remaining, audit_report=result)
        if action in ("probe_other", "lock_test"):
            return replace(self, budget=remaining, used_cheap=True)
        return replace(self, budget=remaining)


@dataclass(frozen=True)
class Value:
    completion: F | float
    false_revision: F | float
    actions: F | float

    @property
    def utility(self):
        return self.completion - self.false_revision / 3


def plan(model, task, belief):
    """Solve exact finite within-task branches, with no access to a world or future labels."""
    zero = model.zero
    null = Value(zero, zero, zero)

    def unit(value, weight):
        if isinstance(weight, F):
            return (value.utility, value.completion, -value.actions)
        # Normalize the tolerance by local probability mass, including on rare branches.
        return tuple(round(x / weight, 12) for x in (value.utility, value.completion, -value.actions))

    def action_value(state, weights, action, mass):
        spend = ACTION_COST[action] * mass
        if action == "stop":
            return null
        if action == "revise":
            future = best(state.after(action), weights)
            harm = sum(w for (z, _, _), w in zip(STATES, weights) if z == state.memory_mode)
            return Value(future.completion, harm + future.false_revision, spend + future.actions)
        positive = tuple(w * q for w, q in zip(weights, model.ones[action, state.door, state.memory_mode]))
        negative = tuple(w - yes for w, yes in zip(weights, positive))
        neg_branch = best(state.after(action, 0), negative)
        pos_branch = Value(sum(positive), zero, zero) if action == "attempt" else best(state.after(action, 1), positive)
        return Value(neg_branch.completion + pos_branch.completion, neg_branch.false_revision + pos_branch.false_revision,
                     spend + neg_branch.actions + pos_branch.actions)

    @lru_cache(maxsize=None)
    def best(state, weights):
        mass = sum(weights)
        if not mass or not state.budget:
            return null
        return max((action_value(state, weights, action, mass) for action in state.legal()), key=lambda value: unit(value, mass))

    total = sum(belief)
    table = {action: action_value(task, tuple(belief), action, total) for action in task.legal()}
    selected = max(table, key=lambda action: unit(table[action], total))
    best.cache_clear()
    return selected, table
