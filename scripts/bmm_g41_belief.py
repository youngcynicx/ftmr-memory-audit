"""Independent forward decomposition and same-frame public decision diagnostics."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import product
from math import prod

from bmm_g4_reference import likelihoods
from bmm_v4_model import DOORS, OBSERVED, STATES, normalize, plan


def mixture(weights, conditionals):
    return tuple(sum(p * c for p, c in zip(weights, column, strict=True))
                 for column in zip(*conditionals, strict=True))


@dataclass(frozen=True)
class JointBelief:
    joint: tuple

    @classmethod
    def from_mass(cls, rows):
        total = sum(map(sum, rows))
        return cls(tuple(tuple(p / total for p in row) for row in rows))

    @property
    def rate(self):
        return tuple(map(sum, self.joint))

    @property
    def conditional(self):
        return tuple(normalize(row) for row in self.joint)

    @property
    def state(self):
        return tuple(map(sum, zip(*self.joint, strict=True)))

    def describe(self, door, memory):
        state = self.state
        fault = state[:4]
        j = 1 + (door == "E")
        return {
            "joint": self.joint, "rate": self.rate, "state_given_rate": self.conditional, "state": state,
            "p_rule_1": sum(state[4:]), "fault_NE": tuple(a + b for a, b in zip(fault, state[4:], strict=True)),
            "p_current_door_fault": sum(p for s, p in zip(STATES, state, strict=True) if s[j]),
            "p_valid_and_fault": sum(p for s, p in zip(STATES, state, strict=True) if s[0] == memory and s[j]),
            "p_stale_without_fault": sum(p for s, p in zip(STATES, state, strict=True) if s[0] != memory and not s[j]),
        }


class ForwardKernel:
    """Unnormalized forward filtering with separately constructed transition columns."""

    def __init__(self, emissions, rates):
        self.columns = tuple(self.transition_columns(r) for r in rates)
        self.likelihood = {
            (action, door, mode, result): tuple(map(float, likelihoods(emissions, action, door, mode, result)))
            for action, door, mode, result in product(OBSERVED, DOORS, (0, 1), (0, 1))
        }

    @staticmethod
    def transition_columns(rates):
        bits = []
        for key in ("rule", "jam", "jam"):
            enter, leave = (float(F(rates[key][name])) for name in ("p01", "p10"))
            bits.append(((1 - enter, enter), (leave, 1 - leave)))
        return tuple(tuple(prod(matrix[a][b] for matrix, a, b in zip(bits, old, new, strict=True))
                           for old in STATES) for new in STATES)

    def predict(self, rows):
        return tuple(tuple(sum(w * p for w, p in zip(row, column, strict=True)) for column in columns)
                     for row, columns in zip(rows, self.columns, strict=True))


class ForwardCursor:
    def __init__(self, kernel, prior):
        self.kernel = kernel
        self.mass = tuple((float(p),) + (0.0,) * 7 for p in prior)
        self.without_latest = None
        self.tick = 0
        self.latest = None

    def start(self, tick):
        if tick != self.tick + 1:
            raise ValueError("Independent filter clock out of sequence")
        self.mass = self.kernel.predict(self.mass)
        if self.without_latest is not None:
            self.without_latest = self.kernel.predict(self.without_latest)
        self.tick = tick

    def observe(self, event):
        if event.tick != self.tick:
            raise ValueError("Independent filter received evidence at the wrong time")
        self.without_latest, self.latest = self.mass, event
        likelihood = self.kernel.likelihood[event.action, event.door, event.memory_mode, event.result]
        self.mass = tuple(tuple(w * l for w, l in zip(row, likelihood, strict=True)) for row in self.mass)

    def beliefs(self):
        now = JointBelief.from_mass(self.mass)
        before = now if self.without_latest is None else JointBelief.from_mass(self.without_latest)
        return before, now


def value_gap(table, better, worse):
    return table[better].utility - table[worse].utility


def latest_attribution(model, frame, before, now, latest, full):
    # Both coordinate sets are propagated to the actual task clock before mixing.
    comparisons = {"both": full}
    if latest is None:
        comparisons.update({name: full for name in ("neither", "rate_only", "state_only")})
    else:
        comparisons["neither"] = plan(model, frame, before.state)
        comparisons["rate_only"] = plan(model, frame, mixture(now.rate, before.conditional))
        comparisons["state_only"] = plan(model, frame, mixture(before.rate, now.conditional))
    choices = {key: result[0] for key, result in comparisons.items()}
    baseline, actual = choices["neither"], choices["both"]
    if baseline == actual:
        mechanism = "no_net_change"
    else:
        reached_by_rate = choices["rate_only"] == actual
        reached_by_state = choices["state_only"] == actual
        mechanism = {
            (True, False): "rate_sufficient", (False, True): "state_sufficient",
            (True, True): "either_sufficient", (False, False): "requires_combination",
        }[reached_by_rate, reached_by_state]
    contrast = None
    if "rule_audit" in full[1]:
        gaps = {key: value_gap(result[1], "rule_audit", "attempt") for key, result in comparisons.items()}
        contrast = {"audit_minus_attempt": gaps,
                    "interaction": gaps["both"] - gaps["rate_only"] - gaps["state_only"] + gaps["neither"]}
    return {"choices": choices, "latest_observation_id": None if latest is None else latest.evidence_id,
            "classification": mechanism, "contrast": contrast,
            "net_change_strict_gap": value_gap(full[1], actual, baseline)}


def budget_attribution(model, frame, belief, actual, global_remaining):
    alternatives = {"audit_legal": "rule_audit" in frame.legal(), "one_extra_slot": None}
    if frame.budget < min(5, global_remaining):
        enlarged = replace(frame, budget=frame.budget + 1)
        action, table = plan(model, enlarged, belief)
        alternatives["one_extra_slot"] = {"action": action, "changes_choice": action != actual,
                                          "strict_gap": value_gap(table, action, actual)}
    return alternatives
