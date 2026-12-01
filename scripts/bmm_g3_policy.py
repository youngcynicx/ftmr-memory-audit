"""The three registered public-state filters and the unchanged v4 decision rule."""

from dataclasses import dataclass
from fractions import Fraction as F
from math import exp, log

from bmm_v4_model import DOORS, OBSERVED, Model, Observation, PublicTask, normalize, plan


ARMS = ("dynamic", "multiscale", "adaptive")


def model_from_rates(emissions, rates, *, exact=False):
    number = F if exact else lambda value: float(F(value))
    rule, jam = ({key: number(value) for key, value in rates[bit].items()} for bit in ("rule", "jam"))
    return Model({**emissions, "rule_enter": 100 * rule["p01"], "rule_revert": 100 * rule["p10"],
                  "jam_enter": 100 * jam["p01"], "jam_stay": 100 * (1 - jam["p10"])}, exact=exact)


def scaled_rates(rates, params, bounds):
    lower, upper = map(F, bounds)
    result = {}
    for bit in ("rule", "jam"):
        enter, leave = (F(rates[bit][name]) for name in ("p01", "p10"))
        kappa = min(upper, max(lower, (enter + leave) * F(params[f"{bit}_scale"])))
        result[bit] = {"p01": enter * kappa / (enter + leave), "p10": leave * kappa / (enter + leave)}
    return result


@dataclass(frozen=True)
class Channel:
    decay: float
    evidence: tuple[float, ...]
    posterior: tuple[float, ...]

    def start(self, clock):
        evidence = tuple(self.decay * value for value in self.evidence)
        center = max(evidence)
        posterior = normalize(tuple(p * exp(value - center) for p, value in zip(clock, evidence, strict=True)))
        return Channel(self.decay, evidence, posterior)

    def observe(self, likelihood, log_likelihood):
        products = tuple(p * q for p, q in zip(self.posterior, likelihood, strict=True))
        predictive = sum(products)
        evidence = tuple(a + b for a, b in zip(self.evidence, log_likelihood, strict=True))
        return Channel(self.decay, evidence, tuple(p / predictive for p in products)), predictive


class PublicPolicy:
    """Receives learned rates/configuration, public events and the current public task."""

    def __init__(self, arm, parameters, fitted_model, *, transition_model=None, adaptive_constants=None):
        if arm not in ARMS or (arm == "dynamic") != (transition_model is not None):
            raise ValueError("Unknown or incomplete estimator")
        self.arm = arm
        self.model = fitted_model
        self.transition_model = transition_model
        self.tick = 0
        self.is_open = False
        self.belief = self.clock = fitted_model.initial
        self.events = {}
        if arm != "dynamic":
            empty = (0.0,) * len(self.belief)
            self.channels = tuple(Channel(float(F(parameters[key])), empty, self.belief) for key in ("fast", "slow"))
        if arm == "multiscale":
            self.fast_weight = float(F(parameters["fast_weight"]))
        if arm == "adaptive":
            self.gain = float(F(parameters["gain"]))
            self.score, self.retention, self.floor, self.ceiling = map(float, map(F, adaptive_constants))

    def start(self, tick):
        if self.is_open or tick != self.tick + 1:
            raise ValueError("Task clock out of order")
        self.tick, self.is_open = tick, True
        if self.arm == "dynamic":
            self.belief = normalize(self.transition_model.predict(self.belief))
        else:
            self.clock = normalize(self.model.predict(self.clock))
            self.channels = tuple(channel.start(self.clock) for channel in self.channels)
            if self.arm == "adaptive":
                self.fast_weight = self.floor + (self.ceiling - self.floor) / (1 + exp(-self.score))
                self.predictive_advantage = 0.0
            fast, slow = (channel.posterior for channel in self.channels)
            weight = self.fast_weight
            self.belief = normalize(tuple(weight * a + (1 - weight) * b for a, b in zip(fast, slow, strict=True)))
        return self.belief

    def observe(self, event: Observation):
        if (type(event) is not Observation or event.action not in OBSERVED or event.door not in DOORS
                or event.memory_mode not in (0, 1) or event.result not in (0, 1) or not event.evidence_id):
            raise ValueError("Expected one public observation")
        if event.evidence_id in self.events:
            if self.events[event.evidence_id] != event:
                raise ValueError("Conflicting payload for evidence ID")
            return self.belief
        if not self.is_open or event.tick != self.tick:
            raise ValueError("Observation outside the active task")
        likelihood = self.model.likelihood(event)
        self.belief = normalize(tuple(p * q for p, q in zip(self.belief, likelihood, strict=True)))
        if self.arm != "dynamic":
            log_likelihood = tuple(map(log, likelihood))
            fast, slow = (channel.observe(likelihood, log_likelihood) for channel in self.channels)
            self.channels = (fast[0], slow[0])
            if self.arm == "adaptive":
                self.predictive_advantage += log(fast[1]) - log(slow[1])
        self.events[event.evidence_id] = event
        return self.belief

    def choose(self, task: PublicTask):
        if not self.is_open or type(task) is not PublicTask or task.budget < 1:
            raise ValueError("Expected a current public task with action budget")
        return plan(self.model, task, self.belief)[0]

    def close(self):
        if not self.is_open:
            raise ValueError("Cannot close an inactive task")
        if self.arm == "adaptive":
            self.score = self.retention * self.score + self.gain * self.predictive_advantage
        self.is_open = False


class PolicyFactory:
    def __init__(self, emissions, fitted_rates, arm_specs):
        self.emissions, self.rates, self.specs = emissions, fitted_rates, arm_specs
        self.fitted_model = model_from_rates(emissions, fitted_rates)

    def make(self, arm, parameters):
        transition = constants = None
        if arm == "dynamic":
            rates = scaled_rates(self.rates, parameters, self.specs[arm]["clip_kappa"])
            transition = model_from_rates(self.emissions, rates)
        if arm == "adaptive":
            constants = tuple(self.specs[arm][key] for key in ("initial_score", "score_retention", "fast_weight_floor", "fast_weight_ceiling"))
        return PublicPolicy(arm, parameters, self.fitted_model, transition_model=transition, adaptive_constants=constants)
