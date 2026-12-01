"""Paired synthetic worlds, legal public memory actions and independent episode scoring."""

from dataclasses import asdict
from hashlib import sha256

from bmm_v4_beliefs import Tracker, state_log_loss
from bmm_v4_model import ACTION_COST, OBSERVED, STATES, Observation, PublicTask, marginal, other, plan


KEYS = (("blue", "red"), ("red", "blue"))


def uniform(*key):
    raw = sha256("|".join(map(str, key)).encode()).digest()
    return (int.from_bytes(raw[:8], "big") >> 11) / (1 << 53)


class World:
    """The simulator and scorer own this object. Trackers receive only observations."""

    def __init__(self, model, namespace, condition, index, task_count):
        self.key = (namespace, condition, index)
        self.model = model
        chain = [0]
        for tick in range(1, task_count + 1):
            row = model.transition[chain[-1]]
            u = uniform(*self.key, "state", tick)
            cumulative = 0.0
            for state, p in enumerate(row):
                cumulative += p
                if u < cumulative:
                    break
            else:
                state = max(i for i, p in enumerate(row) if p > 0)
            chain.append(state)
        self.states = tuple(chain)

    def acquired(self):
        rule, north, east = STATES[self.states[0]]
        if (rule, north, east) != (0, 0, 0):
            raise ValueError("Acquisition requires the certified training start")
        # Try both keys in the certified training interaction, then form records from the successful trials.
        doors = []
        for door, correct in zip(("N", "E"), KEYS[rule], strict=True):
            trials = [{"key": key, "opened": key == correct, "evidence_id": f"acquire:try:{door}:{key}"}
                      for key in ("blue", "red")]
            success, = [attempt for attempt in trials if attempt["opened"]]
            doors.append({**success, "door": door, "trials": trials, "path": ["lobby", door],
                          "path_evidence_id": f"acquire:walk:{door}"})
        return {"tick": 0, "room": "lobby", "doors": doors}

    def reveal(self, tick, action, door, memory_mode, occurrence, *, evidence_id):
        likelihood = self.model.ones[action, door, memory_mode][self.states[tick]]
        result = int(uniform(*self.key, "observation", tick, action, occurrence) < likelihood)
        return Observation(evidence_id, tick, door, action, memory_mode, result)


def claim_version(index, mode, tick, evidence_ids):
    return {"version": index, "mode": mode, "created_at": tick, "supersedes": index - 1 if index else None,
            "claims": {f"unlock:{door}": key for door, key in zip(("N", "E"), KEYS[mode], strict=True)},
            "evidence_ids": list(evidence_ids)}


def allowance(remaining, tasks_left):
    return min(5, (remaining + tasks_left - 1) // tasks_left)


def value_record(value):
    return {"expected_completion": value.completion, "expected_false_revision": value.false_revision,
            "expected_actions": value.actions, "utility": value.utility}


def event_record(event):
    return {**asdict(event), "source": event.source}


def episode(world, declared, task_doors, total_budget, method, parameters, *, compare_prefix=False):
    acquisition = world.acquired()
    observed_keys = tuple(r["key"] for r in acquisition["doors"])
    versions = [claim_version(0, KEYS.index(observed_keys), 0, [r["evidence_id"] for r in acquisition["doors"]])]
    stable_notes = {f"route:{r['door']}": {"path": r["path"], "evidence_id": r["path_evidence_id"]} for r in acquisition["doors"]}
    tracker = Tracker(declared, method, **parameters)
    companion = Tracker(declared, "static_bayes") if compare_prefix else None
    remaining, tasks = total_budget, []
    for tick, door in enumerate(task_doors, 1):
        starting_belief = tracker.start(tick)
        if companion:
            companion.start(tick)
        allocated = allowance(remaining, len(task_doors) - tick + 1)
        state = PublicTask(door, allocated, versions[-1]["mode"])
        task = {"tick": tick, "door": door, "allocated": allocated, "global_before": remaining,
                "initial_version": versions[-1]["version"], "belief_at_start": starting_belief, "steps": []}
        counts = dict.fromkeys(OBSERVED, 0)
        audit_evidence = None
        stop = "local_budget"
        while state.budget:
            before = tracker.belief
            chosen, table = plan(declared, state, before)
            row = {"index": len(task["steps"]) + 1, "before_budget": state.budget, "version": versions[-1]["version"],
                   "room": "lobby", "action": chosen, "legal_actions": state.legal(),
                   "model_prediction": value_record(table[chosen]), "belief_before": before}
            if companion:
                counterfactual, _ = plan(declared, state, companion.belief)
                row["static_on_same_prefix"] = counterfactual
                row["modeled_utility_loss_of_static_choice"] = table[chosen].utility - table[counterfactual].utility
            response = None
            if chosen in OBSERVED:
                counts[chosen] += 1
                evidence = world.reveal(tick, chosen, door, state.memory_mode, counts[chosen],
                                        evidence_id=f"task:{tick}:step:{row['index']}")
                row["observation"] = event_record(evidence)
                response = evidence.result
                subject = other(door) if chosen == "probe_other" else door
                row["memory_ids"] = ([f"route:{subject}", f"unlock:{subject}"] if chosen in {"attempt", "probe_other"}
                                     else [f"route:{subject}"] if chosen == "lock_test" else [])
                tracker.observe(evidence)
                if companion:
                    companion.observe(evidence)
                if chosen == "rule_audit":
                    audit_evidence = evidence
            elif chosen == "revise":
                if audit_evidence is None or audit_evidence.tick != tick or audit_evidence.result != state.audit_report:
                    raise ValueError("Revision lacks scoped public evidence")
                versions.append(claim_version(len(versions), audit_evidence.result, tick, (audit_evidence.evidence_id,)))
                row["revision"] = versions[-1]["version"]
            state = state.after(chosen, response if response is not None else -1)
            remaining -= ACTION_COST[chosen]
            row["after_budget"] = state.budget
            row["belief_after"] = tracker.belief
            task["steps"].append(row)
            if chosen == "attempt" and response:
                stop = "succeeded"
                break
            if chosen == "stop":
                stop = "preserved_uncertainty"
                break
        task.update(stop=stop, final_version=versions[-1]["version"], global_after=remaining)
        tasks.append(task)
    return {"method": method, "budget": total_budget, "acquisition": acquisition,
            "stable_notes": stable_notes, "versions": versions, "tasks": tasks}


def score(world, trace, task_doors):
    """Verify an immutable public ledger against a private world, outside the policy."""
    acquisition = world.acquired()
    if acquisition != trace["acquisition"]:
        raise ValueError("Invalid acquired evidence")
    expected_routes = {f"route:{r['door']}": {"path": r["path"], "evidence_id": r["path_evidence_id"]} for r in acquisition["doors"]}
    expected_start = claim_version(0, 0, 0, [r["evidence_id"] for r in acquisition["doors"]])
    if trace["stable_notes"] != expected_routes or trace["versions"][0] != expected_start:
        raise ValueError("Acquired claims or their evidence were changed")
    remaining, version = trace["budget"], 0
    versions = trace["versions"]
    totals = {key: 0 for key in ("completed", "correct_start", "false_revision", "true_revisions", "diagnostic_cost",
                                "wrong_mapping_uses", "superseded_uses_after_repair", "matched_prefixes", "same_prefix_differences",
                                "positive_same_prefix_regret")}
    brier = log_loss = rule_brier = 0.0
    changes = [tick for tick, index in enumerate(world.states[1:], 1) if STATES[index][0] != STATES[world.states[tick - 1]][0]]
    first_drift = changes[0] if changes else None
    drift_interval_end = changes[1] if len(changes) > 1 else len(task_doors) + 1
    first_repair = None
    archived_wrong = set()
    for tick, (door, task) in enumerate(zip(task_doors, trace["tasks"], strict=True), 1):
        truth = world.states[tick]
        rule = STATES[truth][0]
        allocated = allowance(remaining, len(task_doors) - tick + 1)
        if (task["tick"], task["door"], task["allocated"], task["global_before"], task["initial_version"]) != (
                tick, door, allocated, remaining, version):
            raise ValueError("Illegal task start or replenishment")
        mode = versions[version]["mode"]
        state = PublicTask(door, allocated, mode)
        totals["correct_start"] += mode == rule
        p = task["belief_at_start"]
        if len(p) != len(STATES) or min(p) < 0 or abs(sum(p) - 1.0) > 1e-9:
            raise ValueError("Invalid public prior on the episode ledger")
        brier += sum((q - int(i == truth)) ** 2 for i, q in enumerate(p))
        log_loss += state_log_loss(p, truth)
        rule_brier += (marginal(p, 0) - rule) ** 2
        counts = dict.fromkeys(OBSERVED, 0)
        audit_id = None
        effect = None
        for index, row in enumerate(task["steps"], 1):
            action = row["action"]
            if (effect is not None or row["index"] != index or row["version"] != version or row["room"] != "lobby"
                    or row["before_budget"] != state.budget or tuple(row["legal_actions"]) != state.legal()
                    or action not in state.legal()):
                raise ValueError("Invalid public action or continued terminal task")
            outcome = -1
            if action in OBSERVED:
                counts[action] += 1
                obs = world.reveal(tick, action, door, state.memory_mode, counts[action],
                                   evidence_id=f"task:{tick}:step:{index}")
                if row["observation"] != event_record(obs):
                    raise ValueError("Observation does not replay")
                outcome = obs.result
                if action == "rule_audit":
                    audit_id = obs.evidence_id
                if action in {"probe_other", "lock_test", "rule_audit"}:
                    totals["diagnostic_cost"] += ACTION_COST[action]
                if action in {"attempt", "probe_other"}:
                    subject = door if action == "attempt" else other(door)
                    if row["memory_ids"] != [f"route:{subject}", f"unlock:{subject}"]:
                        raise ValueError("Execution did not cite the consumed memories")
                    totals["wrong_mapping_uses"] += state.memory_mode != rule
                    totals["superseded_uses_after_repair"] += version in archived_wrong
                if action == "attempt" and outcome:
                    effect = "succeeded"
            elif action == "revise":
                if audit_id is None or row["revision"] != version + 1 or versions[version + 1] != claim_version(
                        version + 1, state.audit_report, tick, (audit_id,)):
                    raise ValueError("Unbound, nonversioned or altered revision")
                false = state.memory_mode == rule and state.audit_report != rule
                repair = state.memory_mode != rule and state.audit_report == rule
                totals["false_revision"] += false
                totals["true_revisions"] += repair
                if repair:
                    archived_wrong.add(version)
                    if first_repair is None and first_drift is not None and first_drift <= tick < drift_interval_end:
                        first_repair = tick
                version += 1
            else:
                effect = "preserved_uncertainty"
            if "static_on_same_prefix" in row:
                if row["static_on_same_prefix"] not in state.legal() or row["modeled_utility_loss_of_static_choice"] < -1e-10:
                    raise ValueError("Counterfactual does not share the legal planning problem")
                totals["matched_prefixes"] += 1
                totals["same_prefix_differences"] += action != row["static_on_same_prefix"]
                totals["positive_same_prefix_regret"] += row["modeled_utility_loss_of_static_choice"] > 1e-10
            state = state.after(action, outcome)
            remaining -= ACTION_COST[action]
            if row["after_budget"] != state.budget or remaining < 0:
                raise ValueError("Invalid shared resource debit")
        if effect is None and state.budget:
            raise ValueError("Task abandoned without a legal stop")
        actual_end = effect or "local_budget"
        if (task["stop"], task["final_version"], task["global_after"]) != (actual_end, version, remaining):
            raise ValueError("Terminal or active memory does not replay")
        totals["completed"] += actual_end == "succeeded"
    if version != len(versions) - 1:
        raise ValueError("Unit ledger contains an undocumented version")
    count = len(task_doors)
    return {**totals, "tasks": count, "E": totals["completed"] / count, "actions": trace["budget"] - remaining,
            "realized_utility": (totals["completed"] - totals["false_revision"] / 3) / count,
            "first_drift": first_drift, "first_repair": first_repair,
            "repair_delay": first_repair - first_drift if first_repair is not None else None,
            "joint_brier": brier / count, "joint_log_loss": log_loss / count, "rule_brier": rule_brier / count,
            "old_rule_jammed_task_ticks": sum(STATES[i][0] == 0 and STATES[i][1 + (door == "E")]
                                              for i, door in zip(world.states[1:], task_doors, strict=True))}
