"""Five public evidence trackers for the common v4 task planner."""

from math import exp, log

from bmm_v4_model import METHODS, STATES, marginal, normalize


EPS = 1e-12


class Tracker:
    def __init__(self, model, method, *, decay=1.0, reference=0.0, gain=1.0):
        if method not in METHODS:
            raise ValueError(f"Unknown public tracker {method}")
        self.model = model
        self.method = method
        self.decay, self.reference, self.gain = decay, reference, gain
        self.age_prior = self.belief = model.initial
        self.votes = [0.0] * len(STATES)
        self.support = [bool(p) for p in model.first]
        self.log_evidence = [0.0] * len(STATES)
        self.cusum = [0.0, 0.0, 0.0]
        self.jam_retention = max(0.0, marginal(model.transition[2], 1) - marginal(model.transition[0], 1))
        self.tick = 0
        self.events = {}

    def start(self, tick):
        if tick != self.tick + 1:
            raise ValueError("Public task clocks must increase by one")
        self.tick = tick
        self.age_prior = self.model.predict(self.age_prior)
        if self.method == "dynamic":
            self.belief = normalize(self.model.predict(self.belief))
        elif self.method in {"r5_weighted", "static_bayes"} and tick == 1:
            self.belief = self.model.first
        elif self.method == "recency":
            self.log_evidence = [self.decay * value for value in self.log_evidence]
            self._recency_distribution()
        elif self.method == "cusum":
            self.cusum[1:] = [self.jam_retention * value for value in self.cusum[1:]]
            self._cusum_distribution()
        return self.belief

    def observe(self, event):
        if event.evidence_id in self.events:
            if self.events[event.evidence_id] != event:
                raise ValueError("Conflicting payload for an existing evidence ID")
            return self.belief
        if event.tick != self.tick:
            raise ValueError("Evidence must be attached to the current public task")
        likelihood = self.model.likelihood(event)
        if self.method in {"static_bayes", "dynamic"}:
            self.belief = normalize(tuple(p * q for p, q in zip(self.belief, likelihood)))
        elif self.method == "r5_weighted":
            highest = max(likelihood)
            weight = highest - min(likelihood)
            for i, p in enumerate(likelihood):
                self.votes[i] += weight * (p == highest)
                self.support[i] = self.support[i] and p > 0
            self.belief = normalize(tuple(p * (1 + vote) if ok else 0.0
                                          for p, vote, ok in zip(self.model.first, self.votes, self.support)))
        elif self.method == "recency":
            self.log_evidence = [total + log(max(EPS, p)) for total, p in zip(self.log_evidence, likelihood)]
            self._recency_distribution()
        else:
            weighted = tuple(p * l for p, l in zip(self.age_prior, likelihood))
            numerator = sum(weighted)
            for index in range(3):
                prior = marginal(self.age_prior, index)
                if not EPS < prior < 1 - EPS:
                    continue
                positive = marginal(weighted, index)
                l1 = positive / prior
                l0 = max(0.0, numerator - positive) / (1 - prior)
                log_ratio = log(max(EPS, l1)) - log(max(EPS, l0))
                self.cusum[index] = max(0.0, self.cusum[index] + log_ratio - self.reference)
            self._cusum_distribution()
        self.events[event.evidence_id] = event
        return self.belief

    def _recency_distribution(self):
        relevant = max(ll for ll, p in zip(self.log_evidence, self.age_prior) if p > 0)
        self.belief = normalize(tuple(p * exp(ll - relevant) if p else 0.0
                                      for ll, p in zip(self.log_evidence, self.age_prior)))

    def _cusum_distribution(self):
        marginals = []
        for index in range(3):
            p = min(1.0, marginal(self.age_prior, index))
            discount = exp(-self.gain * self.cusum[index])
            marginals.append(p / (p + (1 - p) * discount) if p > 0 else 0.0)
        self.belief = normalize(self.model.state_row(marginals))


def state_log_loss(belief, index):
    return -log(max(EPS, belief[index]))
