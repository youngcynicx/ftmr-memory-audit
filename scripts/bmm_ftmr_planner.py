"""Public finite-task search for the fixed FTMR diagnostic and budget design."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import log

import numpy as np

from bmm_g4_belief import HierarchicalPolicy
from bmm_g5a_model import COST, OBSERVATIONS, PROBE
from bmm_v4_model import DOORS, STATES, Observation, PublicTask, normalize
from bmm_v4_world import allowance


ACTIONS = (*OBSERVATIONS, "revise", "stop")


def release(global_left, tasks_left, intervention):
    return min(global_left, allowance(global_left, tasks_left) + intervention)


class Task(PublicTask):
    def legal(self):
        actions = super().legal()
        if self.budget and not self.used_cheap:
            return (*actions[:3], PROBE, *actions[3:])
        return actions

    def after(self, action, result=-1):
        if action == PROBE:
            if action not in self.legal() or result not in (0, 1):
                raise ValueError("Illegal reference observation")
            return replace(self, budget=self.budget - COST[PROBE], used_cheap=True)
        return super().after(action, result)


def closed(task_after, action, outcome):
    return not task_after.budget or action == "stop" or (action == "attempt" and outcome == 1)


def emission_percent(model, signal):
    emissions = {query: tuple(round(100 * value) for value in row) for query, row in model.ones.items()}
    for door in DOORS:
        row = tuple(signal[2 * state[0] + state[1 + (door == "E")]] for state in STATES)
        for mode in (0, 1):
            emissions[PROBE, door, mode] = row
    return emissions


def observe(tracker, event, emission):
    """Use the native public update and extend its likelihood alphabet by one probe."""
    if event.action != PROBE:
        return tracker.observe(event)
    if (type(event) is not Observation or event.door not in DOORS or event.memory_mode not in (0, 1)
            or event.result not in (0, 1) or not event.evidence_id):
        raise ValueError("Invalid public diagnostic")
    if event.evidence_id in tracker.events:
        if tracker.events[event.evidence_id] != event:
            raise ValueError("Conflicting payload for evidence ID")
        return tracker.belief
    if not tracker.is_open or event.tick != tracker.tick:
        raise ValueError("Diagnostic outside the active task")
    yes = emission[PROBE, event.door, event.memory_mode]
    likelihood = tuple((percent if event.result else 100 - percent) / 100 for percent in yes)
    if isinstance(tracker, HierarchicalPolicy):
        rows = tuple(tuple(p * q for p, q in zip(row, likelihood, strict=True)) for row in tracker.rows)
        total = sum(map(sum, rows))
        tracker.rows = tuple(tuple(p / total for p in row) for row in rows)
        tracker.belief = tuple(map(sum, zip(*tracker.rows, strict=True)))
    else:
        tracker.belief = normalize(tuple(p * q for p, q in zip(tracker.belief, likelihood, strict=True)))
        log_likelihood = tuple(map(log, likelihood))
        fast, slow = (channel.observe(likelihood, log_likelihood) for channel in tracker.channels)
        tracker.channels = (fast[0], slow[0])
        tracker.predictive_advantage += log(fast[1]) - log(slow[1])
    tracker.events[event.evidence_id] = event
    return tracker.belief


class TaskGraph:
    """The within-task Bellman search with shared public subproblems and batched priors."""

    def __init__(self, root, emission):
        self.frames, self.edges, terminal, factors, known = [], [], [], [], {}

        def node(frame, weights, evidence, done):
            key = (frame, weights, evidence, done)
            if key in known:
                return known[key]
            index = known[key] = len(self.frames)
            self.frames.append(frame)
            factors.append(tuple(value / 100 ** evidence for value in weights))
            links = {}
            self.edges.append(links)
            if done:
                terminal.append(index)
                return index
            for action in frame.legal():
                if action in OBSERVATIONS:
                    likelihood = emission[action, frame.door, frame.memory_mode]
                    replies = ((0, tuple(100 - p for p in likelihood)), (1, likelihood))
                else:
                    replies = ((-1, (1,) * len(STATES)),)
                children = []
                for outcome, row in replies:
                    after = frame.after(action, outcome)
                    updated = tuple(a * b for a, b in zip(weights, row, strict=True))
                    children.append(node(after, updated, evidence + int(outcome != -1), closed(after, action, outcome)))
                links[action] = tuple(children)
            return index

        node(root, (1,) * len(STATES), 0, not root.budget)
        self.factor = np.asarray(factors, dtype=np.float64)
        self.terminal = np.array(terminal, dtype=np.intp)
        valid = np.array([[state[0] == frame.memory_mode for state in STATES] for frame in self.frames])
        self.valid_factor = self.factor * valid
        levels = defaultdict(lambda: defaultdict(list))
        for index, (frame, links) in enumerate(zip(self.frames, self.edges, strict=True)):
            for action, targets in links.items():
                levels[frame.budget][action].append((index, targets[0], targets[-1]))
        self.layers = [
            [(action, np.asarray(groups[action], dtype=np.intp).T)
             for action in ACTIONS if action in groups]
            for _, groups in sorted(levels.items())
        ]

    def solve(self, incoming, futures=None):
        mass = self.factor @ incoming.T
        valid_mass = self.valid_factor @ incoming.T
        values = np.zeros((*mass.shape, 3))
        if futures is not None:
            values[self.terminal] = futures
        order = np.full(values.shape, -np.inf)
        selected = np.full(mass.shape, -1, dtype=np.int8)
        for groups in self.layers:
            for action, (indices, first, second) in groups:
                outcome_value = values[first].copy()
                if action in OBSERVATIONS:
                    outcome_value += values[second]
                if action == "attempt":
                    outcome_value[..., 0] += mass[second]
                if action == "revise":
                    outcome_value[..., 1] += valid_mass[indices]
                outcome_value[..., 2] += COST[action] * mass[indices]
                quality = outcome_value.copy()
                quality[..., 0] -= quality[..., 1] / 3
                quality[..., 1] = outcome_value[..., 0]
                quality[..., 2] *= -1
                quality = np.round(quality / mass[indices, :, None], 12)
                previous = order[indices]
                preferred = ((quality[..., 0] > previous[..., 0]) |
                             ((quality[..., 0] == previous[..., 0]) &
                              ((quality[..., 1] > previous[..., 1]) |
                               ((quality[..., 1] == previous[..., 1]) & (quality[..., 2] > previous[..., 2])))))
                selected[indices] = np.where(preferred, ACTIONS.index(action), selected[indices])
                values[indices] = np.where(preferred[..., None], outcome_value, values[indices])
                order[indices] = np.where(preferred[..., None], quality, previous)
        return values[0], selected


def project_next(tracker, factors):
    """Predict with each native filter after rows of hypothetical within-task evidence."""
    if isinstance(tracker, HierarchicalPolicy):
        matrices = np.asarray([model.transition for model in tracker.transition_models])
        joint = np.einsum("ks,ksn->sn", np.asarray(tracker.rows), matrices)
        return factors @ joint

    mass = factors @ np.asarray(tracker.belief)
    evidence = np.log(factors)
    channels = tracker.channels
    clock = np.array(normalize(tracker.model.predict(tracker.clock)))
    predictive = factors @ np.array([channel.posterior for channel in channels]).T
    advantage = tracker.predictive_advantage + np.log(predictive[:, 0]) - np.log(predictive[:, 1])
    score = tracker.retention * tracker.score + tracker.gain * advantage
    mix = tracker.floor + (tracker.ceiling - tracker.floor) / (1 + np.exp(-score))
    posteriors = []
    for channel in channels:
        discounted = channel.decay * (evidence + channel.evidence)
        products = clock * np.exp(discounted - discounted.max(axis=1, keepdims=True))
        posteriors.append(products / products.sum(axis=1, keepdims=True))
    return mass[:, None] * (mix[:, None] * posteriors[0] + (1 - mix[:, None]) * posteriors[1])


@dataclass(frozen=True)
class Solution:
    graph: TaskGraph
    choice: np.ndarray
    values: np.ndarray
    forecast: dict

    def action(self, node):
        return ACTIONS[self.choice[node]]

    def after(self, node, action, outcome):
        return self.graph.edges[node][action][max(0, outcome)]


class Planner:
    def __init__(self, model, signals):
        self.emissions = {regime: emission_percent(model, signal) for regime, signal in signals.items()}
        self.graphs = {}

    def graph(self, regime, task):
        key = (regime, task)
        if key not in self.graphs:
            self.graphs[key] = TaskGraph(task, self.emissions[regime])
        return self.graphs[key]

    def solve(self, tracker, regime, task, global_left, tasks_left, intervention, next_door):
        graph = self.graph(regime, task)
        futures, forecast = None, {}
        if next_door is not None and tasks_left > 1:
            terminal = graph.terminal
            next_beliefs = project_next(tracker, graph.factor[terminal])
            futures = np.zeros((len(terminal), 1, 3))
            groups = defaultdict(list)
            for offset, node in enumerate(terminal):
                frame = graph.frames[node]
                next_balance = global_left - (task.budget - frame.budget)
                local = release(next_balance, tasks_left - 1, intervention)
                forecast[int(node)] = next_beliefs[offset] / next_beliefs[offset].sum()
                if local:
                    groups[Task(next_door, local, frame.memory_mode)].append(offset)
            for following, offsets in groups.items():
                continuation = self.graph(regime, following)
                predictions, _ = continuation.solve(next_beliefs[offsets])
                futures[offsets, 0, :] = predictions
        values, selected = graph.solve(np.array([tracker.belief]), futures)
        return Solution(graph, selected[:, 0], values[0], forecast)
