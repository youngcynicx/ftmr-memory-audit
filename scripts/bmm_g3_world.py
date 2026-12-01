"""Host-side generation, ledger capture and independent G3 replay."""

from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import accumulate, product
from math import ceil, isfinite
import re
from secrets import token_hex

from bmm_g21_reference import Frame, actions, advance, closes
from bmm_g3_policy import ARMS, model_from_rates
from bmm_g3_protocol import REG_SHA, canonical, read_json, write_json
from bmm_v4_model import ACTION_COST, OBSERVED, STATES, Observation, PublicTask, other
from bmm_v4_world import KEYS, World, allowance, claim_version, event_record, score


SCALE = 1 << 53


def split_cells(spec, split):
    design = spec["world"]["splits"][split]
    return tuple(product(design["rule_kappa"], design["jam_kappa"]))


def roster(spec, split):
    return tuple(product(range(len(split_cells(spec, split))), range(spec["world"]["splits"][split]["worlds_per_stratum"])))


def seed_manifest(path, spec, split, *, freeze_sha=None, create=False):
    cfg = spec["world"]["splits"][split]
    header = {"registration_sha256": REG_SHA, "split": split, "namespace": cfg["namespace"], "freeze_sha256": freeze_sha}
    ids = roster(spec, split)
    if split == "confirmation" and not freeze_sha:
        raise ValueError("Confirmation keys require an existing freeze")
    if not path.exists() and create:
        # Called only under the execution directory's writer lock.
        seed_size = spec["world"]["world_keys"]["world_seed_bits"] // 8
        write_json(path, {**header, "worlds": [[stratum, index, token_hex(seed_size)] for stratum, index in ids]})
    data = read_json(path)
    if any(data.get(key) != value for key, value in header.items()):
        raise ValueError("World manifest has a different split, registration or freeze")
    rows = data["worlds"]
    if (tuple((stratum, index) for stratum, index, _ in rows) != ids
            or any(re.fullmatch(r"[0-9a-f]{64}", seed) is None for _, _, seed in rows)):
        raise ValueError("Invalid fixed roster or world seed")
    return rows


def priority(key, *tokens):
    raw = sha256(canonical([*key, *tokens])).digest()
    return int.from_bytes(raw[:8], "big") >> 11


def generated_rates(spec, cell):
    on = spec["world"]["stationary_on_probability"]
    return {bit: {"p01": F(on[bit]) * F(kappa), "p10": (1 - F(on[bit])) * F(kappa)}
            for bit, kappa in zip(("rule", "jam"), cell, strict=True)}


class FixedLaw:
    def __init__(self, emissions, rates):
        model = model_from_rates(emissions, rates, exact=True)
        self.transitions = tuple(tuple(ceil(SCALE * p) for p in accumulate(row)) for row in model.transition)
        self.emissions = {query: tuple(ceil(SCALE * p) for p in v) for query, v in model.ones.items()}


class FixedWorld(World):
    """Private evaluator state. Only acquired records and observations leave the host."""

    def __init__(self, law, namespace, stratum, index, seed, task_count):
        self.key, self.law = (namespace, stratum, index, seed), law
        states = [0]
        for tick in range(1, task_count + 1):
            states.append(bisect_right(law.transitions[states[-1]], priority(self.key, "state", tick)))
        self.states = tuple(states)

    def reveal(self, tick, action, door, memory_mode, occurrence, *, evidence_id):
        cut = self.law.emissions[action, door, memory_mode][self.states[tick]]
        result = int(priority(self.key, "observation", tick, action, occurrence) < cut)
        return Observation(evidence_id, tick, door, action, memory_mode, result)


def laws(spec, split):
    return tuple(FixedLaw(spec["world"]["emissions_percent"], generated_rates(spec, cell)) for cell in split_cells(spec, split))


def memory_uses(action, door):
    target = other(door) if action == "probe_other" else door
    if action in ("attempt", "probe_other"):
        return [f"route:{target}", f"unlock:{target}"]
    return [f"route:{target}"] if action == "lock_test" else []


def episode(world, actor, doors, budget, arm):
    acquisition = world.acquired()
    acquired = acquisition["doors"]
    versions = [claim_version(0, KEYS.index(tuple(r["key"] for r in acquired)), 0, (r["evidence_id"] for r in acquired))]
    routes = {f"route:{r['door']}": {"path": r["path"], "evidence_id": r["path_evidence_id"]} for r in acquired}
    remaining, tasks = budget, []
    for tick, door in enumerate(doors, 1):
        start = actor.start(tick)
        allocated = allowance(remaining, len(doors) - tick + 1)
        frame = PublicTask(door, allocated, versions[-1]["mode"])
        task = {"tick": tick, "door": door, "allocated": allocated, "global_before": remaining,
                "initial_version": versions[-1]["version"], "belief_at_start": start, "steps": []}
        counts, stop, report = Counter(), "local_budget", None
        while frame.budget:
            action = actor.choose(frame)
            index = len(task["steps"]) + 1
            row = {"index": index, "room": "lobby", "before_budget": frame.budget, "version": versions[-1]["version"],
                   "action": action, "legal_actions": frame.legal(), "belief_before": actor.belief}
            outcome = -1
            if action in OBSERVED:
                counts[action] += 1
                ev = world.reveal(tick, action, door, frame.memory_mode, counts[action], evidence_id=f"task:{tick}:step:{index}")
                outcome = ev.result
                row.update(observation=event_record(ev), memory_ids=memory_uses(action, door))
                actor.observe(ev)
                if action == "rule_audit":
                    report = ev
            elif action == "revise":
                if report is None or report.tick != tick or report.result != frame.audit_report:
                    raise ValueError("Host rejected a revision without fresh public evidence")
                row["revision"] = len(versions)
                versions.append(claim_version(len(versions), report.result, tick, (report.evidence_id,)))
            frame = frame.after(action, outcome)
            remaining -= ACTION_COST[action]
            row.update(after_budget=frame.budget, belief_after=actor.belief)
            task["steps"].append(row)
            if action == "attempt" and outcome == 1:
                stop = "succeeded"
                break
            if action == "stop":
                stop = "preserved_uncertainty"
                break
        actor.close()
        task.update(stop=stop, final_version=versions[-1]["version"], global_after=remaining)
        tasks.append(task)
    return {"method": arm, "budget": budget, "acquisition": acquisition, "stable_notes": routes, "versions": versions, "tasks": tasks}


def check_belief(recorded, rebuilt):
    if len(recorded) != len(rebuilt) or any(not isfinite(a) or abs(a - b) > 1e-12 for a, b in zip(recorded, rebuilt, strict=True)):
        raise ValueError("Public belief replay mismatch")


def replay_policy(trace, actor, doors):
    """Rebuild using the public ledger alone, independent of the live host's world."""
    version = 0
    for tick, (door, task) in enumerate(zip(doors, trace["tasks"], strict=True), 1):
        check_belief(task["belief_at_start"], actor.start(tick))
        frame = Frame(door, task["allocated"], trace["versions"][version]["mode"])
        ended = not frame.slots
        seen_report = None
        for row in task["steps"]:
            action = row["action"]
            if ended or tuple(row["legal_actions"]) != actions(frame):
                raise ValueError("Replay detected illegal or post-terminal action")
            check_belief(row["belief_before"], actor.belief)
            public = PublicTask(door, frame.slots, frame.mode, frame.cheap_used, frame.report, frame.revised)
            if actor.choose(public) != action:
                raise ValueError("Frozen public choice did not replay")
            outcome = -1
            if action in OBSERVED:
                ev = Observation(**{key: value for key, value in row["observation"].items() if key != "source"})
                if row["memory_ids"] != memory_uses(action, door):
                    raise ValueError("Invalid public memory citations")
                actor.observe(ev)
                outcome = ev.result
                if action == "rule_audit":
                    seen_report = ev.evidence_id
            elif "observation" in row:
                raise ValueError("Non-observation action carried an observation")
            if action == "revise":
                version += 1
                if seen_report is None or trace["versions"][version]["evidence_ids"] != [seen_report]:
                    raise ValueError("Revision used an expired or missing report")
            check_belief(row["belief_after"], actor.belief)
            frame = advance(frame, action, outcome)
            ended = closes(frame, action, outcome)
        if not ended:
            raise ValueError("Task ended without a terminal event")
        actor.close()


def score_trace(world, trace, doors, budget, arm):
    if trace["method"] != arm or arm not in ARMS or trace["budget"] != budget or len(trace["tasks"]) != len(doors):
        raise ValueError("Wrong arm, budget or task count in ledger")
    scored = score(world, trace, doors)
    counts = Counter({action: 0 for action in ACTION_COST})
    claims, first_change_end = 0, None
    for task in trace["tasks"]:
        tick = task["tick"]
        truth = KEYS[STATES[world.states[tick]][0]]
        if (scored["first_drift"] is not None and tick > scored["first_drift"] and first_change_end is None
                and STATES[world.states[tick]][0] != STATES[world.states[tick - 1]][0]):
            first_change_end = tick
        for step in task["steps"]:
            counts[step["action"]] += 1
            if step["action"] == "revise":
                old = KEYS[trace["versions"][step["version"]]["mode"]]
                new = KEYS[trace["versions"][step["revision"]]["mode"]]
                claims += sum(a == t and b != t for a, b, t in zip(old, new, truth, strict=True))
    if claims != 2 * scored["false_revision"] or sum(ACTION_COST[a] * n for a, n in counts.items()) != scored["actions"]:
        raise ValueError("Action or revision accounting disagrees across scorers")
    fields = ("completed", "tasks", "correct_start", "false_revision", "true_revisions", "diagnostic_cost", "actions",
              "wrong_mapping_uses", "first_drift", "first_repair", "repair_delay")
    result = {k: scored[k] for k in fields}
    result.update(action_counts=dict(counts), wrong_claims=claims,
                  repair_censored_at=(first_change_end or len(doors) + 1) if scored["first_drift"] and scored["first_repair"] is None else None)
    return result
