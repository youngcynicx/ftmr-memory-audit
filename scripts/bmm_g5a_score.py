"""Independent normalized-rational reference and evidence scoring for G5-A."""

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import log2

from bmm_g21_reference import COST, Frame, actions, advance, closes
from bmm_g3_policy import model_from_rates
from bmm_g4_reference import forward, positive
from bmm_g5a_model import METRICS, PROBE, historical_events
from bmm_v4_model import STATES, normalize


REPLIES = ("attempt", "probe_other", "lock_test", "rule_audit", PROBE)
ZERO = (F(0),) * len(METRICS)


def known_rate_belief(cfg, true_rates, root):
    """Scorer-only calibration. This function receives no realized state."""
    events, tick = historical_events(root)
    current = normalize(forward(cfg.emissions, true_rates, events, tick))
    law = model_from_rates(cfg.emissions, true_rates, exact=True)
    return (current,), (law.transition,)


def as_frame(model_frame):
    return Frame(model_frame.door, model_frame.local, model_frame.memory, model_frame.cheap,
                 model_frame.report, model_frame.revised)


def choose_score(metrics):
    complete = metrics[0] + metrics[1]
    return complete - (metrics[2] + metrics[3]) / 3, complete, -metrics[6]


def add_metrics(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


class ReferenceScorer:
    """A separate recurrence that updates a normalized full joint until the task boundary."""

    def __init__(self, emissions, signal, doors, next_cap, matrices):
        self.matrices = matrices
        self.signal = None if signal is None else tuple(map(int, signal))
        self.next_door = doors[1]
        self.next_cap = next_cap
        self.likelihood = {}
        for door, mode, query in product(doors, (0, 1), REPLIES):
            if query == PROBE:
                if signal is None:
                    continue
                bit = 1 if door == "N" else 2
                yes = tuple(F(signal[2 * s[0] + s[bit]], 100) for s in STATES)
            else:
                yes = tuple(positive(emissions, s, query, door, mode) for s in STATES)
            self.likelihood[door, mode, query] = (tuple(1 - x for x in yes), yes)

    def _legal(self, task, frame):
        if not frame.slots:
            return ()
        base = list(actions(frame))
        if task == 0 and not frame.cheap_used and self.signal is not None:
            base.insert(base.index("lock_test") + 1, PROBE)
        return tuple(base)

    def _weighted_responses(self, frame, rows, action):
        if action not in REPLIES:
            yield -1, F(1), rows
            return
        for outcome, likelihood in enumerate(self.likelihood[frame.door, frame.mode, action]):
            weighted = tuple(tuple(p * q for p, q in zip(row, likelihood, strict=True)) for row in rows)
            mass = sum(map(sum, weighted))
            if mass:
                yield outcome, mass, tuple(tuple(p / mass for p in row) for row in weighted)

    def _predict(self, joint):
        totals = [F(0)] * len(STATES)
        for row, matrix in zip(joint, self.matrices, strict=True):
            for weight, probabilities in zip(row, matrix, strict=True):
                totals = [a + weight * q for a, q in zip(totals, probabilities, strict=True)]
        return tuple(totals)

    def _step(self, task, frame, funds, action, outcome, rows):
        """Advance independently through the historical frame interpreter."""
        cost = 1 if action == PROBE else COST[action]
        if action not in self._legal(task, frame) or not cost <= frame.slots <= funds:
            raise ValueError("Independent scorer rejected an action or cost")
        if action == PROBE:
            after = replace(frame, slots=frame.slots - 1, cheap_used=True)
        else:
            after = advance(frame, action, outcome)
        remaining = funds - cost
        gains = [F(0)] * len(METRICS)
        gains[6] = F(cost)
        if action == PROBE:
            gains[8] = F(1)
        if action == "attempt" and outcome == 1:
            gains[task] = F(1)
        if action == "revise":
            same = sum(p for row in rows for s, p in zip(STATES, row, strict=True) if s[0] == frame.mode)
            gains[2 + task] = same
            gains[4 + task] = 1 - same
        if closes(after, action, outcome):
            if task == 1:
                return None, tuple(gains)
            predicted = self._predict(rows)
            gains[7] = sum(p for s, p in zip(STATES, predicted, strict=True) if s[0] == after.mode)
            new_task = Frame(self.next_door, min(self.next_cap, remaining), after.mode)
            return (1, new_task, remaining, (predicted,)), tuple(gains)
        return (task, after, remaining, rows), tuple(gains)

    def read_tree(self, frame, rows, tree):
        """Evaluate each possible response under a serialized continuation, including its debits."""
        def visit(state, node):
            if state is None or not state[1].slots:
                if node is not None:
                    raise ValueError("Continuation beyond terminal task or budget")
                return ZERO
            if node is None:
                raise ValueError("Plan omitted a positive-probability continuation")
            task, frame, funds, probabilities = state
            action, next_nodes = node
            children = dict(next_nodes)
            wanted = {0, 1} if action in REPLIES else {-1}
            if len(children) != len(next_nodes) or set(children) != wanted:
                raise ValueError("Malformed response branch")
            total = ZERO
            for outcome, p, conditioned in self._weighted_responses(frame, probabilities, action):
                child, gain = self._step(task, frame, funds, action, outcome, conditioned)
                realised = add_metrics(gain, visit(child, children[outcome]))
                total = add_metrics(total, tuple(p * x for x in realised))
            return total
        return visit((0, as_frame(frame), frame.global_left, rows), tree)

    def optimum(self, root, rows):
        """Reference optimizer, reserved for declared spot checks and gate candidates."""
        @lru_cache(maxsize=None)
        def best(state):
            if state is None or not state[1].slots:
                return ZERO
            task, frame, _, _ = state
            return max((for_action(state, a) for a in self._legal(task, frame)), key=choose_score)

        def for_action(state, action):
            task, frame, funds, probabilities = state
            total = ZERO
            for outcome, p, conditioned in self._weighted_responses(frame, probabilities, action):
                child, gain = self._step(task, frame, funds, action, outcome, conditioned)
                realised = add_metrics(gain, best(child))
                total = add_metrics(total, tuple(p * x for x in realised))
            return total

        frame = as_frame(root)
        table = {action: for_action((root.task, frame, root.global_left, rows), action)
                 for action in self._legal(root.task, frame)}
        best.cache_clear()
        return max(table, key=lambda a: choose_score(table[a])), table


def condition_state(rows, predicate):
    filtered = tuple(tuple(p if predicate(s) else F(0) for p, s in zip(row, STATES, strict=True)) for row in rows)
    mass = sum(map(sum, filtered))
    return tuple(tuple(p / mass for p in row) for row in filtered)


def strata_for(frame):
    by_door = 1 + (frame.door == "E")
    return (tuple(s[0] == frame.memory and bool(s[by_door]) for s in STATES),
            tuple(s[0] != frame.memory and not s[by_door] for s in STATES))


def entropy_information(table):
    """Compute mutual information at 65 digits, with an independent float check."""
    row_mass = tuple(map(sum, table))
    col_mass = tuple(map(sum, zip(*table, strict=True)))
    with localcontext() as ctx:
        ctx.prec = 65
        total = Decimal(0)
        separate = 0.0
        for i, row in enumerate(table):
            for j, p in enumerate(row):
                if p:
                    ratio = p / (row_mass[i] * col_mass[j])
                    decimal_ratio = Decimal(ratio.numerator) / ratio.denominator
                    total += (Decimal(p.numerator) / p.denominator) * decimal_ratio.ln() / Decimal(2).ln()
                    separate += float(p) * log2(float(ratio))
        if abs(float(total) - separate) > 1e-13:
            raise ValueError("Independent entropy arithmetic disagrees")
        return format(total, ".18g")


def evidence_value(frame, belief, likelihoods):
    a, b = strata_for(frame)
    stale = tuple(s[0] != frame.memory for s in STATES)
    subsets = (a, b, stale)
    mass = [sum(p for p, selected in zip(belief, group, strict=True) if selected) for group in subsets]
    evidence, posteriors, likelihood_by_condition = [], [], [[], []]
    by_rule = [[], []]
    for channel in likelihoods:
        weighted = tuple(p * l for p, l in zip(belief, channel, strict=True))
        z = sum(weighted)
        grouped = [sum(p for p, take in zip(weighted, group, strict=True) if take) for group in subsets]
        evidence.append(z)
        posteriors.append({"A": grouped[0] / z, "B": grouped[1] / z, "stale": grouped[2] / z,
                           "state": tuple(p / z for p in weighted)})
        for i in (0, 1):
            likelihood_by_condition[i].append(grouped[i] / mass[i])
        by_rule[0].append(z - grouped[2])
        by_rule[1].append(grouped[2])
    total_ab = mass[0] + mass[1]
    ab = tuple(tuple(mass[i] / total_ab * e for e in likelihood_by_condition[i]) for i in (0, 1))
    return {
        "prior_A": mass[0], "prior_B": mass[1], "prior_stale": mass[2], "p_outcome": tuple(evidence),
        "outcome_given_A": tuple(likelihood_by_condition[0]), "outcome_given_B": tuple(likelihood_by_condition[1]),
        "posterior_given_outcome": posteriors,
        "expected_posterior_stale_given_A_or_B": tuple(
            sum(q * p["stale"] for q, p in zip(channel, posteriors, strict=True)) for channel in likelihood_by_condition),
        "information_A_vs_B_bits": entropy_information(ab), "information_rule_bits": entropy_information(by_rule),
    }
