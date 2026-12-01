"""Outcome-blind matching, paired execution and exact scorer-only references."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256

from bmm_g21_reference import COST, Frame, Reference, actions, advance, allocation, closes
from bmm_g3_protocol import canonical, sha
from bmm_g4_reference import forward, positive
from bmm_g4_trial_policy import make_actor
from bmm_g41_belief import JointBelief, mixture
from bmm_g41_ledger import at_root, events_for_root
from bmm_v4_model import ACTION_COST, OBSERVED, STATES, PublicTask, Observation, normalize, plan
from bmm_v4_world import allowance, claim_version, event_record


RETRY, VERIFY = "attempt", "rule_audit"


@dataclass(frozen=True)
class Origin:
    world: object
    index: int
    tick: int
    budget: int
    method: str
    root: dict
    category: str
    public_sha256: str


def eligible_origins(world, lane):
    history = lane["history"]
    for row in lane["prefixes"]:
        tick = row["tick"]
        if row["step"] != 2 or tick >= len(history["tasks"]) or VERIFY not in row["legal_actions"]:
            continue
        root = at_root(history, row)
        first, = root["current_task"]["steps"]
        if first["action"] != RETRY or first["observation"]["result"] != 0:
            continue
        rule, north, east = STATES[world.states[tick]]
        version = root["versions"][-1]
        jam = north if row["frame"]["door"] == "N" else east
        category = None
        if rule == version["mode"] and jam:
            category = "A"
        elif rule != version["mode"] and not jam and STATES[world.states[version["created_at"]]][0] == version["mode"]:
            category = "B"
        if category:
            yield Origin(world, lane["world"], tick, history["budget"], lane["method"], root, category, sha(canonical(root)))


def local(origin):
    return origin.root["frame"]["budget"]


def select_matches(origins, spec):
    """Match only by permitted pre-intervention public fields and scorer strata."""
    bins = defaultdict(lambda: {"A": {}, "B": {}})
    for origin in origins:
        bins[origin.public_sha256][origin.category].setdefault((origin.index, origin.tick), origin)
    all_pairs = [(a, b) for group in bins.values() for a in group["A"].values() for b in group["B"].values()]
    if any(a.root != b.root for a, b in all_pairs):
        raise ValueError("Public matching digest collision")
    primary = defaultdict(list)
    for a, b in all_pairs:
        if a.budget == spec["primary_budget"]:
            primary[b.tick, b.index].append((a, b))
    selected = []
    for key in sorted(primary)[: spec["maximum_origins"] // 4]:
        a, b = min(primary[key], key=lambda pair: (pair[0].index, pair[0].public_sha256))
        selected.append((a, b))
        pref = spec["alternate_budget_preference"]
        alternates = [(x, y) for x, y in all_pairs if x.budget in pref and (
            x.index, y.index, x.tick) == (a.index, b.index, a.tick)]
        if alternates:
            selected.append(min(alternates, key=lambda pair: (
                -abs(local(pair[0]) - local(a)), pref.index(pair[0].budget), pair[0].public_sha256)))
    return selected, {
        "eligible_public_keys": len(bins),
        "shared_public_keys": sum(bool(group["A"] and group["B"]) for group in bins.values()),
        "primary_drift_world_ticks_with_matches": len(primary),
    }


def actor_at_root(cfg, duplicate, root, method):
    actor = make_actor(cfg, method, duplicate)
    by_tick = defaultdict(list)
    for event in events_for_root(root):
        by_tick[event.tick].append(event)
    tick = root["current_task"]["tick"]
    for t in range(1, tick + 1):
        actor.start(t)
        for event in by_tick[t]:
            actor.observe(event)
        if t != tick:
            actor.close()
    return actor


def independent_frame(public):
    return Frame(public.door, public.budget, public.memory_mode, public.used_cheap, public.audit_report, public.revised)


def exact_tables(cfg, true_rates, duplicate, root):
    tick = root["current_task"]["tick"]
    frame = PublicTask(**root["frame"])
    events = events_for_root(root)
    raw = tuple(tuple(p * m for m in forward(cfg.emissions, cfg.rates(rate), events, tick))
                for rate, p in zip(cfg.kappas, cfg.prior, strict=True))
    joint = JointBelief.from_mass(raw)
    beliefs = {
        "hierarchical": joint.state,
        "freeze_weights": mixture(cfg.prior, joint.conditional),
        "dynamic": normalize(forward(cfg.emissions, cfg.fixed_rates, events, tick)),
        "known_rate": normalize(forward(cfg.emissions, true_rates, events, tick)),
    }
    fitted = cfg.fitted_rates
    engine = Reference({**cfg.emissions, "rule_enter": 100 * F(fitted["rule"]["p01"]),
                        "rule_revert": 100 * F(fitted["rule"]["p10"]), "jam_enter": 100 * F(fitted["jam"]["p01"]),
                        "jam_stay": 100 * (1 - F(fitted["jam"]["p10"]))}, exact=True)
    tables, chosen = {}, {}
    for name, belief in beliefs.items():
        a, values = engine.solve(independent_frame(frame), belief)
        production, table = plan(cfg.exact_model, frame, belief)
        for action, row in values.items():
            equivalent = table[action]
            if (row.completed, row.false_events, row.spent, row.utility) != (
                    equivalent.completion, equivalent.false_revision, equivalent.actions, equivalent.utility):
                raise ValueError("Independent rational action value differs from shared planner")
        if a != production:
            raise ValueError("Independent rational action ranking differs from shared planner")
        chosen[name] = a if name == "known_rate" else actor_at_root(cfg, duplicate, root, name).choose(frame)
        tables[name] = {
            "optimal": a, "audit_minus_attempt": str(values[VERIFY].utility - values[RETRY].utility),
            "values": {key: {"completion": str(v.completed), "false_revision": str(v.false_events),
                             "cost": str(v.spent), "utility": str(v.utility)} for key, v in values.items()}
        }
    chosen["adaptive"] = actor_at_root(cfg, duplicate, root, "adaptive").choose(frame)
    hold = tables["known_rate"]["values"]
    reference_best = F(hold[chosen["known_rate"]]["utility"])
    return {"rate_posterior_exact": tuple(map(str, joint.rate)),
            "state_given_rate_exact": tuple(tuple(map(str, row)) for row in joint.conditional),
            "known_rate_state_exact": tuple(map(str, beliefs["known_rate"])), "deployed_actions": chosen,
            "in_task_optimal_continuation": tables,
            "known_rate_regret_of_each_choice": {m: str(reference_best - F(hold[a]["utility"])) for m, a in chosen.items()}}


def run_branch(cfg, duplicate, origin, action):
    """Keep the environment in the host and feed only Obs and PublicTask to the controller."""
    root = origin.root
    actor = actor_at_root(cfg, duplicate, root, "hierarchical")
    versions = list(root["versions"])
    global_remaining = root["global_remaining"]
    frame = PublicTask(**root["frame"])
    tracks = []
    for tick in (origin.tick, origin.tick + 1):
        prior_steps = root["current_task"]["steps"] if tick == origin.tick else ()
        if tick != origin.tick:
            actor.start(tick)
            frame = PublicTask(cfg.doors[tick - 1], allowance(global_remaining, len(cfg.doors) - tick + 1), frame.memory_mode)
        start = {"frame": {"door": frame.door, "slots": frame.budget, "mode": frame.memory_mode},
                 "version": versions[-1]["version"], "global_remaining": global_remaining}
        counts = Counter(x["action"] for x in prior_steps if x["action"] in OBSERVED)
        steps, succeeded, report = [], False, None
        while frame.budget:
            chosen = action if tick == origin.tick and not steps else actor.choose(frame)
            index = len(prior_steps) + len(steps) + 1
            row = {"action": chosen, "index": index, "version": versions[-1]["version"]}
            outcome = -1
            if chosen in OBSERVED:
                counts[chosen] += 1
                event = origin.world.reveal(tick, chosen, frame.door, frame.memory_mode, counts[chosen],
                                            evidence_id=f"task:{tick}:step:{index}")
                row.update(observation=event_record(event), observation_key=(tick, chosen, counts[chosen]))
                outcome = event.result
                actor.observe(event)
                if chosen == VERIFY:
                    report = event
            elif chosen == "revise":
                if report is None or report.result != frame.audit_report:
                    raise ValueError("No current public report for revision")
                new = claim_version(len(versions), frame.audit_report, tick, (report.evidence_id,))
                row["revision"] = new["version"]
                versions.append(new)
            frame = frame.after(chosen, outcome)
            global_remaining -= ACTION_COST[chosen]
            row.update(local_after=frame.budget, global_after=global_remaining)
            steps.append(row)
            succeeded = chosen == RETRY and outcome == 1
            if succeeded or chosen == "stop":
                break
        actor.close()
        tracks.append({"tick": tick, "start": start, "steps": steps, "completed": succeeded,
                       "global_after": global_remaining, "local_after": frame.budget})
    return {"forced": action, "tasks": tracks, "versions": versions}


def raw_outcome(world, cfg, tick, action, door, mode, occurrence):
    """Independent rational reconstruction of the original observation tape."""
    digest = sha256(canonical([*world.key, "observation", tick, action, occurrence])).digest()
    draw = (int.from_bytes(digest[:8], "big") >> 11)
    return int(F(draw, 1 << 53) < positive(cfg.emissions, STATES[world.states[tick]], action, door, mode))


def grade_branch(cfg, duplicate, origin, branch):
    """Independent legality, score and paired observation reconciliation."""
    root = origin.root
    frame = independent_frame(PublicTask(**root["frame"]))
    actor = actor_at_root(cfg, duplicate, root, "hierarchical")
    version, global_remaining = root["versions"][-1]["version"], root["global_remaining"]
    score = []
    for tick, task in zip((origin.tick, origin.tick + 1), branch["tasks"], strict=True):
        if tick != origin.tick:
            actor.start(tick)
            frame = Frame(cfg.doors[tick - 1], allocation(global_remaining, len(cfg.doors) - tick + 1), frame.mode)
        actual_start = {"frame": {"door": frame.door, "slots": frame.slots, "mode": frame.mode},
                        "version": version, "global_remaining": global_remaining}
        if actual_start != task["start"] or task["tick"] != tick:
            raise ValueError("Counterfactual task start mismatch")
        state = STATES[origin.world.states[tick]][0]
        prior_steps = root["current_task"]["steps"] if tick == origin.tick else ()
        counts = Counter(x["action"] for x in prior_steps if x["action"] in OBSERVED)
        correct = false = 0
        start_valid, ended, complete, report = frame.mode == state, frame.slots == 0, False, None
        for n, row in enumerate(task["steps"], 1):
            action = row["action"]
            index = len(prior_steps) + n
            public = PublicTask(frame.door, frame.slots, frame.mode, frame.cheap_used, frame.report, frame.revised)
            expected = branch["forced"] if tick == origin.tick and n == 1 else actor.choose(public)
            if ended or row["version"] != version or action not in actions(frame) or action != expected or row["index"] != index:
                raise ValueError("Counterfactual action fails the independent controller replay")
            outcome = -1
            if action in OBSERVED:
                counts[action] += 1
                outcome = raw_outcome(origin.world, cfg, tick, action, frame.door, frame.mode, counts[action])
                event = Observation(f"task:{tick}:step:{index}", tick, frame.door, action, frame.mode, outcome)
                if (row["observation"] != event_record(event)
                        or tuple(row["observation_key"]) != (tick, action, counts[action])):
                    raise ValueError("Counterfactual observation differs from sealed tape")
                actor.observe(event)
                if action == VERIFY:
                    report = event
            if action == "revise":
                if report is None:
                    raise ValueError("Missing evidence for counterfactual memory write")
                version += 1
                revision = branch["versions"][version]
                if row["revision"] != version or revision != claim_version(version, frame.report, tick, (report.evidence_id,)):
                    raise ValueError("Counterfactual memory version does not preserve provenance")
                correct += frame.mode != state and frame.report == state
                false += frame.mode == state and frame.report != state
            global_remaining -= COST[action]
            frame = advance(frame, action, outcome)
            if row["global_after"] != global_remaining or row["local_after"] != frame.slots:
                raise ValueError("Counterfactual budget mismatch")
            complete = action == RETRY and outcome == 1
            ended = closes(frame, action, outcome)
        actor.close()
        if not ended or task["completed"] != complete or (task["global_after"], task["local_after"]) != (
                global_remaining, frame.slots):
            raise ValueError("Counterfactual terminal mismatch")
        score.append({"completed": complete, "correct_revisions": correct, "false_revisions": false,
                      "global_remaining": global_remaining, "local_remaining": frame.slots,
                      "valid_memory_at_start": start_valid,
                      "attempt_count_after_root": sum(row["action"] == RETRY for row in task["steps"])})
    if version != len(branch["versions"]) - 1:
        raise ValueError("Counterfactual branch carried an unsupported memory version")
    return {"immediate": score[0], "next_task": score[1]}


def score_matches(cfg, true_rates, duplicate, matches):
    result = []
    for number, (a, b) in enumerate(matches, 1):
        root = a.root
        actions_ref = exact_tables(cfg, true_rates, duplicate, root)
        members = []
        for origin in (a, b):
            frame = PublicTask(**origin.root["frame"])
            for method, choice in actions_ref["deployed_actions"].items():
                if method != "known_rate" and actor_at_root(cfg, duplicate, origin.root, method).choose(frame) != choice:
                    raise ValueError("An identical public key must reproduce all deployed choices")
            chain = [STATES[s] for s in origin.world.states]
            last = max((i for i in range(1, origin.tick + 1) if chain[i][0] != chain[i - 1][0]), default=None)
            branches = {}
            for action in (RETRY, VERIFY):
                branch = run_branch(cfg, duplicate, origin, action)
                branches[action] = {"public": branch, "score": grade_branch(cfg, duplicate, origin, branch)}
            members.append({"source": {"world": origin.index, "tick": origin.tick, "budget": origin.budget,
                                       "method": origin.method}, "stratum": origin.category,
                            "scorer_only": {"state": chain[origin.tick], "next_state": chain[origin.tick + 1],
                                            "tasks_since_last_switch_inclusive": None if last is None else origin.tick - last + 1},
                            "branches": branches})
        result.append({"match": number, "public_sha256": a.public_sha256, "public_origin": root,
                       "exact_action_analysis_scorer_only": actions_ref, "origins": members})
    return result
