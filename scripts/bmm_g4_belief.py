"""Public finite-hypothesis filtering over one rule and two execution-fault bits."""

from bmm_v4_model import DOORS, OBSERVED, Observation, PublicTask, normalize, plan


def is_new_observation(event, events, tick, is_open):
    if (type(event) is not Observation or event.action not in OBSERVED or event.door not in DOORS
            or event.memory_mode not in (0, 1) or event.result not in (0, 1) or not event.evidence_id):
        raise ValueError("Expected one public observation")
    if event.evidence_id in events:
        if events[event.evidence_id] != event:
            raise ValueError("Conflicting payload for evidence ID")
        return False
    if not is_open or event.tick != tick:
        raise ValueError("Observation outside the active task")
    return True


class HierarchicalPolicy:
    """One unnormalized state row per rate during an update, with joint normalization."""

    def __init__(self, model, transition_models, prior, *, freeze_weights=False):
        if len(transition_models) != len(prior) or not prior or any(p <= 0 for p in prior):
            raise ValueError("Every transition hypothesis requires positive prior mass")
        self.model = model
        self.transition_models = tuple(transition_models)
        self.prior = normalize(tuple(prior))
        self.freeze_weights = freeze_weights
        self.rows = tuple(tuple(mass * p for p in model.initial) for mass in self.prior)
        self.belief = model.initial
        self.tick = 0
        self.is_open = False
        self.events = {}

    @property
    def rate_posterior(self):
        return tuple(sum(row) for row in self.rows)

    def start(self, tick):
        if self.is_open or tick != self.tick + 1:
            raise ValueError("Task clock out of order")
        self.rows = tuple(model.predict(row) for model, row in zip(self.transition_models, self.rows, strict=True))
        self.belief = tuple(map(sum, zip(*self.rows, strict=True)))
        self.tick, self.is_open = tick, True
        return self.belief

    def observe(self, event: Observation):
        if not is_new_observation(event, self.events, self.tick, self.is_open):
            return self.belief
        likelihood = self.model.likelihood(event)
        rows = tuple(tuple(p * q for p, q in zip(row, likelihood, strict=True)) for row in self.rows)
        if self.freeze_weights:
            self.rows = tuple(tuple(mass * p for p in normalize(row))
                              for mass, row in zip(self.prior, rows, strict=True))
        else:
            evidence_mass = sum(map(sum, rows))
            if evidence_mass <= 0:
                raise ValueError("Public evidence has zero support under the declared model")
            self.rows = tuple(tuple(p / evidence_mass for p in row) for row in rows)
        self.events[event.evidence_id] = event
        self.belief = tuple(map(sum, zip(*self.rows, strict=True)))
        return self.belief

    def choose(self, task: PublicTask):
        if not self.is_open or type(task) is not PublicTask or task.budget < 1:
            raise ValueError("Expected a current public task with action budget")
        return plan(self.model, task, self.belief)[0]

    def close(self):
        if not self.is_open:
            raise ValueError("Cannot close an inactive task")
        self.is_open = False
