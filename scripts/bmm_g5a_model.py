"""Public two-task contract and frozen estimator inputs for G5-A."""

from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import product

from bmm_g41_mechanism import actor_at_root
from bmm_g4_reference import forward, positive
from bmm_g41_ledger import events_for_root
from bmm_v4_model import DOORS, STATES, normalize


PROBE = "reference_probe"
OBSERVATIONS = ("attempt", "probe_other", "lock_test", PROBE, "rule_audit")
CHEAP = ("probe_other", "lock_test", PROBE)
COST = dict(zip((*OBSERVATIONS, "revise", "stop"), (1, 1, 1, 1, 2, 1, 0), strict=True))
METHODS = ("fixed", "hierarchical", "adaptive", "exchangeable_counts")
METRICS = ("current_completed", "next_completed", "current_false_revision", "next_false_revision",
           "current_correct_revision", "next_correct_revision", "cost", "next_memory_valid", "reference_probe_used")


@dataclass(frozen=True)
class Frame:
    task: int
    door: str
    local: int
    global_left: int
    memory: int
    cheap: bool = False
    report: int = -1
    revised: bool = False


class Contract:
    def __init__(self, emissions, signal, doors, next_cap):
        self.doors = doors
        self.next_cap = next_cap
        if signal is not None and (len(signal) != 4 or any(type(p) is not int or not 0 < p < 100 for p in signal)):
            raise ValueError("The public cue must have overlapping binary support at all states")
        self.signal = None if signal is None else tuple(signal)
        self.table = {
            (action, door, memory): self._probability_percent(emissions, action, door, memory)
            for action, door, memory in product(OBSERVATIONS, DOORS, (0, 1))
            if action != PROBE or self.signal is not None
        }

    def _probability_percent(self, emissions, action, door, memory):
        if action == PROBE:
            bit = 1 + (door == "E")
            return tuple(self.signal[2 * state[0] + state[bit]] for state in STATES)
        return tuple(int(100 * positive(emissions, state, action, door, memory)) for state in STATES)

    def legal(self, frame):
        if not frame.local:
            return ()
        options = ["attempt"]
        if not frame.cheap:
            options.extend(CHEAP if frame.task == 0 and self.signal is not None else CHEAP[:2])
        if frame.local >= COST["rule_audit"] and frame.report == -1:
            options.append("rule_audit")
        if frame.report == 1 - frame.memory and not frame.revised:
            options.append("revise")
        return (*options, "stop")

    def after(self, frame, action, outcome):
        cost = COST[action]
        if action not in self.legal(frame) or not cost <= frame.local <= frame.global_left:
            raise ValueError("Action exceeds the public permissions or remaining budget")
        following = replace(frame, local=frame.local - cost, global_left=frame.global_left - cost)
        if action == "revise":
            following = replace(following, memory=frame.report, revised=True)
        elif action in CHEAP:
            following = replace(following, cheap=True)
        elif action == "rule_audit":
            following = replace(following, report=outcome)
        return following

    def opens_next(self, after):
        return Frame(1, self.doors[1], min(after.global_left, self.next_cap), after.global_left, after.memory)

    def likelihood_ints(self, frame, action, outcome):
        positive_row = self.table[action, frame.door, frame.memory]
        return positive_row if outcome else tuple(100 - p for p in positive_row)


def closes(after, action, outcome):
    return not after.local or action == "stop" or (action == "attempt" and outcome == 1)


def start_frame(root, budget):
    trial = root["frame"]
    slots, total = budget["current_local"], budget["suffix_global"]
    if slots > total or total > root["global_remaining"]:
        raise ValueError("G5-A suffix reservation exceeds the original public remainder")
    return Frame(0, trial["door"], slots, total, trial["memory_mode"], trial["used_cheap"],
                 trial["audit_report"], trial["revised"])


def bridge(rows, matrices):
    """Project a joint rate/current-state belief onto current/next-state pairs."""
    return tuple(tuple(
        sum(row[i] * transition[i][j] for row, transition in zip(rows, matrices, strict=True))
        for j in range(len(STATES))) for i in range(len(STATES)))


def marginal_current(pair):
    return tuple(map(sum, pair))


def historical_events(root):
    events = events_for_root(root)
    if len(events) != len({event.evidence_id for event in events}):
        raise ValueError("Public prefix contains duplicate evidence IDs")
    return events, root["current_task"]["tick"]


def exchangeable(cfg, events, tick):
    """Exact equivalent of G4's clock prior times exchangeable event counts."""
    clock = [forward(cfg.emissions, cfg.rates(k), (), tick) for k in cfg.kappas]
    state = [sum(p * row[i] for p, row in zip(cfg.prior, clock, strict=True)) for i in range(len(STATES))]
    groups = Counter((e.action, e.door, e.memory_mode, e.result) for e in events)
    for (action, door, memory, result), count in groups.items():
        yes = cfg.exact_model.ones[action, door, memory]
        likelihood = yes if result else tuple(1 - p for p in yes)
        state = [p * q ** count for p, q in zip(state, likelihood, strict=True)]
    return normalize(tuple(state))


def public_beliefs(cfg, duplicate, root):
    """Comparators see the same public prefix and the public calibration only."""
    events, tick = historical_events(root)
    single = (cfg.exact_fixed.transition,)
    fixed = normalize(forward(cfg.emissions, cfg.fixed_rates, events, tick))
    state_mass = [forward(cfg.emissions, cfg.rates(k), events, tick) for k in cfg.kappas]
    weighted = tuple(tuple(p * x for x in r) for p, r in zip(cfg.prior, state_mass, strict=True))
    total = sum(map(sum, weighted))
    hierarchical = tuple(tuple(x / total for x in r) for r in weighted)
    adapt_actor = actor_at_root(cfg, duplicate, root, "adaptive")
    adaptive = normalize(tuple(F(format(x, ".15g")) for x in adapt_actor.belief))
    counts = exchangeable(cfg, events, tick)
    return {
        "fixed": ((fixed,), single),
        "hierarchical": (hierarchical, tuple(m.transition for m in cfg.models[True])),
        "adaptive": ((adaptive,), single),
        "exchangeable_counts": ((counts,), single),
    }
