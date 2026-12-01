"""Public G4-B trackers and ablations behind the shared G3 planner."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import exp, log

from bmm_g3_policy import PublicPolicy, model_from_rates
from bmm_g4_belief import HierarchicalPolicy, is_new_observation
from bmm_v4_model import Observation, PublicTask, normalize, plan


@dataclass(frozen=True)
class RuleTransition:
    enter: float
    leave: float

    def predict(self, row):
        zero, one = row
        return ((1 - self.enter) * zero + self.leave * one,
                self.enter * zero + (1 - self.leave) * one)


class MarginalFaultEmissions:
    """Independent clock-only nuisance weights shared across rule hypotheses."""

    initial = (1.0, 0.0)

    def __init__(self, model, fitted_jam):
        self.model = model
        self.enter, self.leave = fitted_jam
        self.jam = 0.0
        self.weights = (1.0, 0.0, 0.0, 0.0)

    def start(self):
        self.jam = self.enter * (1 - self.jam) + (1 - self.leave) * self.jam
        on, off = self.jam, 1 - self.jam
        self.weights = (off * off, off * on, on * off, on * on)

    def likelihood(self, event):
        state_likelihood = self.model.likelihood(event)
        return tuple(sum(w * p for w, p in zip(self.weights, state_likelihood[i:i + 4], strict=True))
                     for i in (0, 4))

    def lift(self, belief):
        return tuple(p * w for p in belief for w in self.weights)


class CountsPolicy:
    """Exchangeable event counts observed against the current clock-only prior."""

    def __init__(self, clock):
        self.clock = clock
        self.events = {}
        self.counts = Counter()
        self.belief = clock.belief

    def _condition(self):
        evidence = [0.0] * len(self.clock.belief)
        for (action, door, memory, outcome), count in sorted(self.counts.items()):
            event = Observation("count-category", self.clock.tick, door, action, memory, outcome)
            likelihood = self.clock.model.likelihood(event)
            evidence = [a + count * log(p) for a, p in zip(evidence, likelihood, strict=True)]
        center = max(a for a, p in zip(evidence, self.clock.belief, strict=True) if p > 0)
        self.belief = normalize(tuple(p * exp(a - center) if p else 0.0
                                      for a, p in zip(evidence, self.clock.belief, strict=True)))

    def start(self, tick):
        self.clock.start(tick)
        self._condition()

    def close(self):
        self.clock.close()

    def observe(self, event):
        if is_new_observation(event, self.events, self.clock.tick, self.clock.is_open):
            key = event.action, event.door, event.memory_mode, event.result
            self.counts[key] += 1
            self.events[event.evidence_id] = event
            self._condition()


class TrialActor:
    """Common public controller and equal duplicate deliveries to all arms."""

    def __init__(self, model, tracker, duplicate, *, ignore_provenance=False, fault_emissions=None):
        self.model = model
        self.tracker = tracker
        self.duplicate = duplicate
        self.ignore_provenance = ignore_provenance
        self.fault_emissions = fault_emissions
        self.rate_history = []
        self.duplicate_ids = []

    @property
    def belief(self):
        belief = self.tracker.belief
        return self.fault_emissions.lift(belief) if self.fault_emissions is not None else belief

    def start(self, tick):
        self.tracker.start(tick)
        if self.fault_emissions is not None:
            self.fault_emissions.start()
        self.observed_per_action = Counter()
        return self.belief

    def close(self):
        self.tracker.close()
        rate = getattr(self.tracker, "rate_posterior", None)
        self.rate_history.append(rate)

    def choose(self, task: PublicTask):
        if type(task) is not PublicTask or task.budget < 1:
            raise ValueError("Expected one current public action frame")
        return plan(self.model, task, self.belief)[0]

    def _deliver(self, event):
        self.tracker.observe(event)
        if self.ignore_provenance:
            self.tracker.events.clear()

    def observe(self, event: Observation):
        self._deliver(event)
        self.observed_per_action[event.action] += 1
        if (event.action == self.duplicate["action"]
                and self.observed_per_action[event.action] == self.duplicate["occurrence_per_task"]):
            for _ in range(self.duplicate["replays"]):
                self._deliver(event)
                self.duplicate_ids.append(event.evidence_id)
        return self.belief


def make_actor(cfg, method, duplicate):
    model = cfg.factory.fitted_model
    fault_emissions = None
    if method == "fixed_prior_mean":
        kappa = sum(p * k for p, k in zip(cfg.prior, cfg.kappas, strict=True))
        fixed = model_from_rates(cfg.emissions, cfg.rates(kappa))
        tracker = PublicPolicy("dynamic", {}, model, transition_model=fixed)
    elif method == "no_fault_state":
        jam = tuple(float(Fraction(cfg.fitted_rates["jam"][key])) for key in ("p01", "p10"))
        fault_emissions = MarginalFaultEmissions(model, jam)
        transitions = tuple(RuleTransition(float(k * cfg.on), float(k * (1 - cfg.on))) for k in cfg.kappas)
        tracker = HierarchicalPolicy(fault_emissions, transitions, tuple(map(float, cfg.prior)))
    elif method == "exchangeable_counts":
        tracker = CountsPolicy(cfg.make("hierarchical"))
    else:
        tracker = cfg.make("hierarchical" if method == "no_provenance" else method)
    return TrialActor(model, tracker, duplicate, ignore_provenance=method == "no_provenance",
                      fault_emissions=fault_emissions)
