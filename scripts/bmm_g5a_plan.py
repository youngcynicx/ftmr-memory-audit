"""Exact integer-weight Bellman solver for the frozen two-task mechanism."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from math import gcd, lcm

from bmm_g5a_model import COST, METRICS, OBSERVATIONS, PROBE, closes


EMPTY = (0,) * len(METRICS)
POWERS = tuple(100 ** i for i in range(11))
OUTCOMES = {action: (0, 1) for action in OBSERVATIONS}


def integer_weights(pair):
    denominator = lcm(*(x.denominator for row in pair for x in row))
    weights = tuple(tuple(x.numerator * (denominator // x.denominator) for x in row) for row in pair)
    divisor = gcd(*(x for row in weights for x in row))
    return tuple(tuple(x // divisor for x in row) for row in weights)


def quality(values):
    complete = values[0] + values[1]
    return (3 * complete - values[2] - values[3], complete, -values[6])


@dataclass(frozen=True)
class Solution:
    chosen: str
    values: dict
    continuations: dict


class Planner:
    """The bridge retains correlations through the only task transition."""

    def __init__(self, contract, pair):
        self.contract = contract
        self.weights = integer_weights(pair)
        self.current_mass = tuple(map(sum, self.weights))
        self.start = (1,) * len(self.current_mass)
        self._best = lru_cache(maxsize=None)(self._choose)
        self._project = lru_cache(maxsize=None)(self._next_weights)
        self._mass = lru_cache(maxsize=None)(self._state_mass)

    def _state_mass(self, tick, factors):
        if tick:
            return factors
        return tuple(m * x for m, x in zip(self.current_mass, factors, strict=True))

    def _next_weights(self, factors):
        return tuple(sum(m * x for m, x in zip(col, factors, strict=True))
                     for col in zip(*self.weights, strict=True))

    def _response(self, frame, factors, action, outcome):
        after = self.contract.after(frame, action, outcome)
        updated = factors
        if action in OBSERVATIONS:
            likelihood = self.contract.likelihood_ints(frame, action, outcome)
            updated = tuple(x * p for x, p in zip(factors, likelihood, strict=True))
        return after, updated

    def _advance(self, after, updated, action, outcome):
        if not closes(after, action, outcome):
            return after, updated
        if after.task:
            return None, None
        return self.contract.opens_next(after), self._project(updated)

    def _evaluate(self, frame, factors, action):
        """Store mass times 100^global_left times every conditional expectation."""
        spent = COST[action]
        observed = action in OBSERVATIONS
        conversion = POWERS[spent - int(observed)]
        result = [0] * len(METRICS)
        for outcome in OUTCOMES.get(action, (-1,)):
            after, updated = self._response(frame, factors, action, outcome)
            masses = self._mass(frame.task, updated)
            mass = sum(masses)
            if not mass:
                continue
            following, follow_weights = self._advance(after, updated, action, outcome)
            future = EMPTY if following is None else self._best(following, follow_weights)[1]
            present = list(future)
            at_after_scale = POWERS[after.global_left]
            present[6] += spent * mass * at_after_scale
            if action == "attempt" and outcome == 1:
                present[frame.task] += mass * at_after_scale
            if action == "revise":
                start = 4 * frame.memory
                wrong = sum(masses[start:start + 4])
                present[2 + frame.task] += wrong * at_after_scale
                present[4 + frame.task] += (mass - wrong) * at_after_scale
            if action == PROBE:
                present[8] += mass * at_after_scale
            if frame.task == 0 and following.task == 1:
                start = 4 * following.memory
                present[7] += sum(follow_weights[start:start + 4]) * at_after_scale
            result = [a + b * conversion for a, b in zip(result, present, strict=True)]
        return tuple(result)

    def _choose(self, frame, factors):
        if not frame.local:
            return None, EMPTY
        options = ((action, self._evaluate(frame, factors, action)) for action in self.contract.legal(frame))
        return max(options, key=lambda item: quality(item[1]))

    def _tree(self, frame, factors, action):
        children = []
        for outcome in OUTCOMES.get(action, (-1,)):
            after, updated = self._response(frame, factors, action, outcome)
            following, follow_weights = self._advance(after, updated, action, outcome)
            continuation = None
            if following is not None and following.local:
                chosen, _ = self._best(following, follow_weights)
                continuation = self._tree(following, follow_weights, chosen)
            children.append((outcome, continuation))
        return action, tuple(children)

    def solve(self, frame, *, trees=True):
        table = {action: self._evaluate(frame, self.start, action) for action in self.contract.legal(frame)}
        chosen = max(table, key=lambda a: quality(table[a]))
        denominator = sum(self.current_mass) * POWERS[frame.global_left]
        values = {action: tuple(F(x, denominator) for x in seq) for action, seq in table.items()}
        continuations = {a: self._tree(frame, self.start, a) for a in table} if trees else {}
        self._best.cache_clear()
        self._mass.cache_clear()
        self._project.cache_clear()
        return Solution(chosen, values, continuations)
