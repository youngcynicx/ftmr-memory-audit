"""Scorer-only rational likelihoods and conditional continuation values."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import prod


STATES = tuple(product((0, 1), repeat=3))


def positive(emissions, state, action, door, memory):
    rule, north, east = state
    if action == "rule_audit":
        true_positive = emissions["audit_accuracy"]
        return F(true_positive if rule else 100 - true_positive, 100)
    if action == "lock_test":
        jam = north if door == "N" else east
        return F(emissions["lock_sensitivity" if jam else "lock_false_alarm"], 100)
    if action in ("attempt", "probe_other"):
        jam = north if (door == "N") == (action == "attempt") else east
        return F(emissions["attempt_success"][2 * (rule != memory) + jam], 100)
    raise ValueError(f"Invalid reference observation {action}")


def likelihoods(emissions, action, door, memory, result):
    successes = tuple(positive(emissions, state, action, door, memory) for state in STATES)
    return successes if result else tuple(1 - p for p in successes)


def forward(emissions, rates, events, tick):
    """Compute the likelihood joint with the final state for a single specified rate."""
    transition = []
    for name in ("rule", "jam", "jam"):
        enter, leave = (F(rates[name][key]) for key in ("p01", "p10"))
        transition.append(((1 - enter, enter), (leave, 1 - leave)))
    columns = [
        [prod(bit[a][b] for bit, a, b in zip(transition, old, new, strict=True)) for old in STATES]
        for new in STATES
    ]
    masses = (F(1),) + (F(0),) * 7
    for clock in range(1, tick + 1):
        masses = tuple(sum(a * b for a, b in zip(masses, weights, strict=True)) for weights in columns)
        for event in events:
            if event.tick == clock:
                likelihood = likelihoods(emissions, event.action, event.door, event.memory_mode, event.result)
                masses = tuple(a * b for a, b in zip(masses, likelihood, strict=True))
    return masses


def values(emissions, belief, task):
    """Evaluate each legal first action using conditional posteriors down the tree."""
    emissions_by_query = {
        (action, memory, result): likelihoods(emissions, action, task.door, memory, result)
        for action, memory, result in product(("attempt", "probe_other", "lock_test", "rule_audit"),
                                              (0, 1), (0, 1))
    }

    def first(budget, memory, cheap, report, revised, probabilities):
        result = {"stop": F(0)}
        if not budget:
            return result
        queries = [("attempt", 1)]
        if not cheap:
            queries.extend((("probe_other", 1), ("lock_test", 1)))
        if budget >= 2 and report == -1:
            queries.append(("rule_audit", 2))
        for action, cost in queries:
            utility = F(0)
            for outcome in (0, 1):
                observation = emissions_by_query[action, memory, outcome]
                weighted = tuple(p * q for p, q in zip(probabilities, observation, strict=True))
                mass = sum(weighted)
                if mass == 0:
                    continue
                if action == "attempt" and outcome == 1:
                    utility += mass
                    continue
                conditioned = tuple(p / mass for p in weighted)
                utility += mass * best(
                    budget - cost, memory, cheap or action in ("probe_other", "lock_test"),
                    outcome if action == "rule_audit" else report, revised, conditioned,
                )
            result[action] = utility
        if report in (0, 1) and report != memory and not revised:
            false = sum(p for (rule, _, _), p in zip(STATES, probabilities, strict=True) if rule == memory)
            result["revise"] = best(budget - 1, report, cheap, report, True, probabilities) - false / 3
        return result

    @lru_cache(maxsize=None)
    def best(*args):
        return max(first(*args).values())

    result = first(task.budget, task.memory_mode, task.used_cheap, task.audit_report, task.revised, tuple(belief))
    best.cache_clear()
    return result
