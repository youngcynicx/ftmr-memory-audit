"""Independent normalized Bellman evaluator for the frozen two-door contract."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from itertools import product


STATES = tuple(product((0, 1), repeat=3))
OBSERVATIONS = ("attempt", "probe_other", "lock_test", "rule_audit")
COST = {"attempt": 1, "probe_other": 1, "lock_test": 1, "rule_audit": 2, "revise": 1, "stop": 0}


@dataclass(frozen=True)
class Frame:
    door: str
    slots: int
    mode: int
    cheap_used: bool = False
    report: int = -1
    revised: bool = False


@lru_cache(maxsize=None)
def actions(frame):
    if not frame.slots:
        return ("stop",)
    options = ["attempt"]
    if not frame.cheap_used:
        options.extend(("probe_other", "lock_test"))
    if frame.report == -1 and frame.slots >= 2:
        options.append("rule_audit")
    if not frame.revised and frame.report == 1 - frame.mode:
        options.append("revise")
    options.append("stop")
    return tuple(options)


def allocation(balance, count):
    whole, rest = divmod(balance, count)
    return min(5, whole + int(rest > 0))


@lru_cache(maxsize=None)
def advance(frame, action, outcome):
    if action not in actions(frame):
        raise ValueError("Action outside the independent legal set")
    left = frame.slots - COST[action]
    if action == "revise":
        return replace(frame, slots=left, mode=frame.report, revised=True)
    if action == "rule_audit":
        return replace(frame, slots=left, report=outcome)
    if action in ("probe_other", "lock_test"):
        return replace(frame, slots=left, cheap_used=True)
    return replace(frame, slots=left)


def closes(frame_after, action, outcome):
    return action == "stop" or (action == "attempt" and outcome == 1) or frame_after.slots == 0


@dataclass(frozen=True)
class Value:
    completed: F | float
    false_events: F | float
    spent: F | float

    @property
    def utility(self):
        return self.completed - self.false_events / 3

    def __add__(self, other):
        return Value(self.completed + other.completed, self.false_events + other.false_events, self.spent + other.spent)

    def scale(self, weight):
        return Value(self.completed * weight, self.false_events * weight, self.spent * weight)


ZERO = Value(F(0), F(0), F(0))


def numeric_key(value):
    v = (value.utility, value.completed, -value.spent)
    return tuple(round(x, 12) for x in v) if isinstance(value.completed, float) else v


class Reference:
    """Build the stochastic law directly from the registered table, independent of v4 plan/filter."""

    def __init__(self, profile, *, exact=True):
        self.exact = exact
        prob = (lambda i: F(i, 100)) if exact else (lambda i: i / 100)
        self.zero, self.one = prob(0), prob(100)
        self.initial = (self.one, *(self.zero for _ in STATES[1:]))
        self.null = Value(self.zero, self.zero, self.zero)

        def bernoulli(bit, yes):
            return yes if bit else 1 - yes

        rules = (prob(profile["rule_enter"]), 1 - prob(profile["rule_revert"]))
        locks = (prob(profile["jam_enter"]), prob(profile["jam_stay"]))
        self.matrix = tuple(tuple(bernoulli(out[0], rules[begin[0]]) * bernoulli(out[1], locks[begin[1]])
                                  * bernoulli(out[2], locks[begin[2]]) for out in STATES) for begin in STATES)
        success = tuple(prob(p) for p in profile["attempt_success"])
        self.tables = {}
        for door, mode in product(("N", "E"), (0, 1)):
            index = 1 if door == "N" else 2
            self.tables[door, mode, "attempt"] = tuple(success[(state[0] != mode) * 2 + state[index]] for state in STATES)
            self.tables[door, mode, "probe_other"] = tuple(success[(state[0] != mode) * 2 + state[3 - index]] for state in STATES)
            self.tables[door, mode, "lock_test"] = tuple(prob(profile["lock_sensitivity"] if state[index] else
                                                               profile["lock_false_alarm"]) for state in STATES)
            self.tables[door, mode, "rule_audit"] = tuple(prob(profile["audit_accuracy"] if state[0] else
                                                               100 - profile["audit_accuracy"]) for state in STATES)

    def predict(self, posterior):
        return tuple(sum(p * q for p, q in zip(posterior, column, strict=True)) for column in zip(*self.matrix, strict=True))

    def conditioned(self, p, door, mode, action, outcome):
        positive = self.tables[door, mode, action]
        if not outcome:
            positive = tuple(1 - q for q in positive)
        masses = tuple(a * b for a, b in zip(p, positive, strict=True))
        total = sum(masses)
        return (total, tuple(w / total for w in masses)) if total else (total, ())

    def observation_branches(self, frame, p, action):
        if action not in OBSERVATIONS:
            yield -1, self.one, p
            return
        for outcome in (0, 1):
            probability, conditional = self.conditioned(p, frame.door, frame.mode, action, outcome)
            if probability:
                yield outcome, probability, conditional

    def immediate(self, frame, p, action, outcome):
        false = self.zero
        if action == "revise":
            false = sum(q for q, truth in zip(p, STATES, strict=True) if truth[0] == frame.mode)
        return Value(self.one if action == "attempt" and outcome else self.zero, false, COST[action] * self.one)

    def solve(self, frame, p, *, balance=None, future_doors=()):
        """Enumerate all conditional continuations. Forecasted state is fixed within a task."""
        if balance is None:
            balance = frame.slots

        def value_of(current, belief, funds, future, action):
            after_funds = funds - COST[action]
            gain = self.null
            for outcome, probability, conditional in self.observation_branches(current, belief, action):
                following = advance(current, action, outcome)
                step = self.immediate(current, conditional, action, outcome)
                if closes(following, action, outcome):
                    if future:
                        across = Frame(future[0], allocation(after_funds, len(future)), following.mode)
                        step += best(across, self.predict(conditional), after_funds, future[1:])
                else:
                    step += best(following, conditional, after_funds, future)
                gain += step.scale(probability)
            return gain

        @lru_cache(maxsize=None)
        def best(current, belief, funds, future):
            return max((value_of(current, belief, funds, future, action) for action in actions(current)), key=numeric_key)

        table = {action: value_of(frame, tuple(p), balance, future_doors, action) for action in actions(frame)}
        best.cache_clear()
        return max(table, key=lambda a: numeric_key(table[a])), table
