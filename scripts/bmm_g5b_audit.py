"""Audit one public intervention on the sealed G5-A policy trees."""

import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
import gzip
import json
from pathlib import Path

from bmm_g3_protocol import ROOT, file_sha, git, read_json, write_json
from bmm_g4_config import Configuration, DIR as G4_DIR
from bmm_g41_ledger import w2_rates
from bmm_g5a_model import COST, METRICS, OBSERVATIONS, PROBE, Contract, Frame, bridge, historical_events, start_frame
from bmm_g5a_plan import Planner
from bmm_g5a_run import frozen_sources, registry
from bmm_g5a_score import ReferenceScorer, as_frame, choose_score, condition_state, known_rate_belief
from bmm_v4_model import STATES


G5_A = ROOT / "projects/bayesian-memory-maze/g5-a"
G5_B = G5_A.with_name("g5-b")
BASE = "8d5c36f9034da3c5a9994ea790d8539fce42ca0c"
PROTOCOL_SHA256 = "42c34e316587b39bf8d46ce7c362238766ba186918e634b6ad4d7d8828754b1d"
SEALED = {
    "summary.json": "0880c9350c3a2bcc30408972c81a6685111b842ff9afca75220f6a3c95ee19bc",
    "witnesses.json": "f1bd878e16214d1d7b7d2613fa843e5780312c93de6aabe435169bcf32abeba5",
    "information-values.jsonl.gz": "e1e4dd572aa621b43d6920d0cfdd76ace74ea05eb8d5ff5e385b14087fcf4781",
}
KEYS = (1, 3, 4, 5, 7)
ARMS = ("D0", "D2", "candidate")
SCOPES = ("overall", "B")
TASKS = ("current", "next")
AUDIT = "rule_audit"
ALL_FAILED = ((0, PROBE, 0),) + ((0, "attempt", 0),) * 4 + ((1, "attempt", 0),)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sealed_inputs():
    require(file_sha(G5_B / "G5-B-PROTOCOL.md") == PROTOCOL_SHA256, "G5-B protocol hash mismatch")
    git("merge-base", "--is-ancestor", BASE, "HEAD")
    require(all(file_sha(G5_A / name) == digest for name, digest in SEALED.items()), "G5-A seal mismatch")
    summary = read_json(G5_A / "summary.json")
    require(summary["decision"] == "G5_A_PASS", "Expected the verified G5-A result")
    frozen_sources(summary["source_freeze"]["commit"])
    study = registry()
    budget = study["budgets"]["B3"]
    require(tuple(budget[name] for name in ("current_local", "suffix_global", "next_local_cap")) == (5, 10, 5)
            and study["costs"] == COST, "Unexpected B3 budget or costs")
    g4_registry = G4_DIR / "G4-EXPERIMENT-REGISTRY.json"
    g4_bytes = git("show", f"{BASE}:{g4_registry.relative_to(ROOT).as_posix()}")
    require(json.loads(g4_bytes) == read_json(g4_registry), "Frozen G4 registry changed")

    unique = {}
    for witness in read_json(G5_A / "witnesses.json"):
        unique.setdefault(witness["history_signature"], witness)
    witnesses = {row["match"]: row for row in unique.values()}
    require(tuple(witnesses) == KEYS, "Unexpected first keys for distinct public histories")
    archived = {}
    with gzip.open(G5_A / "information-values.jsonl.gz", "rt", encoding="utf-8") as ledger:
        for row in map(json.loads, ledger):
            key, method, regime = (row[name] for name in ("match", "method", "regime"))
            if key not in witnesses or row["budget"] != "B3" or regime not in ARMS[:2]:
                continue
            if method != "hierarchical" and (method != "known_rate" or key not in (5, 7)):
                continue
            record_key = (key, method, regime)
            require(record_key not in archived and witnesses[key]["public_sha256"] == row["public_sha256"],
                    "Duplicate or unmatched archived tree")
            archived[record_key] = row
    require(len(archived) == 14, "Missing frozen comparison trees")
    return study, json.loads(g4_bytes)["g4_b"], witnesses, archived


def hierarchy_at_root(cfg, events, tick):
    tracker = cfg.make("hierarchical", exact=True)
    for clock in range(1, tick + 1):
        tracker.start(clock)
        for event in events:
            if event.tick == clock:
                tracker.observe(event)
        if clock < tick:
            tracker.close()
    return tracker.rows, tuple(model.transition for model in tracker.transition_models)


def sealed_tree(record):
    def freeze(node):
        if node is None:
            return None
        action, children = node
        return action, tuple((reply, freeze(child)) for reply, child in children)

    return freeze(record["continuations"][record["chosen"]])


def triggers(root, frame, prefix, action, legal):
    if (frame.task != 1 or frame.local < 4 or frame.global_left < 4
            or frame.memory != root.memory or action != "attempt" or AUDIT not in legal
            or not prefix or prefix[-1] != (1, "attempt", 0)):
        return False
    first_task_actions = {name for task, name, _ in prefix if task == 0}
    return ((0, PROBE, 0) in prefix and first_task_actions.isdisjoint((AUDIT, "revise"))
            and sum(task == 1 and name == "attempt" for task, name, _ in prefix) == 1)


def splice_audit(planner, root, baseline):
    def visit(frame, factors, node, prefix):
        if node is None:
            return None
        action, children = node
        if triggers(root, frame, prefix, action, planner.contract.legal(frame)):
            return planner._tree(frame, factors, AUDIT)
        updated = []
        for reply, child in children:
            after, weights = planner._response(frame, factors, action, reply)
            following, projected = planner._advance(after, weights, action, reply)
            updated.append((reply, visit(following, projected, child, (*prefix, (frame.task, action, reply)))))
        return node if tuple(updated) == children else (action, tuple(updated))

    return visit(root, planner.start, baseline, ())


def public_frame(runtime):
    task, frame, funds, _ = runtime
    return Frame(task, frame.door, frame.slots, funds, frame.mode, frame.cheap_used, frame.report, frame.revised)


def validate_splice(reference, root, joint, baseline, candidate, key):
    edits = {}
    all_failed_kept = False

    def walk(runtime, old, new, prefix):
        nonlocal all_failed_kept
        if old is None or new is None:
            require(old is new, f"Tree termination changed outside a trigger on key {key}")
            return
        frame = public_frame(runtime)
        _, policy_frame, _, posterior = runtime
        action, replies = old
        if prefix == ALL_FAILED:
            require(action == AUDIT and old == new, f"Existing all-failure audit changed on key {key}")
            all_failed_kept = True
        if triggers(root, frame, prefix, action, reference._legal(frame.task, policy_frame)):
            require(new[0] == AUDIT, f"Eligible retry was not changed on key {key}")
            choice, values = reference.optimum(frame, posterior)
            require(choice == action and integrate(reference, frame, posterior, new)[0] == values[AUDIT],
                    f"Frozen hierarchical continuation disagrees on key {key}")
            edits[prefix] = (frame, old, new)
            return
        require(action == new[0] and tuple(reply for reply, _ in replies) == tuple(reply for reply, _ in new[1]),
                f"Untriggered public node changed on key {key}")
        for reply, _, rows in reference._weighted_responses(policy_frame, posterior, action):
            after, _ = reference._step(*runtime[:3], action, reply, rows)
            walk(after, dict(replies)[reply], dict(new[1])[reply], (*prefix, (frame.task, action, reply)))

    walk((0, as_frame(root), root.global_left, joint), baseline, candidate, ())
    require(bool(edits) == (key in (5, 7)) and all_failed_kept == bool(edits),
            f"Unexpected trigger coverage on key {key}")
    return edits


def integrate(reference, root, joint, tree):
    """Track response mass and per-task debits, starting at either task."""
    counts = Counter()

    def visit(runtime, node, probability):
        if runtime is None or not runtime[1].slots:
            require(node is None, "Tree continues after the terminal task")
            counts["terminal_mass"] += probability
            return
        require(node is not None, "Tree omits a supported continuation")
        task, frame, funds, posterior = runtime
        name = TASKS[task]
        action, children = node
        replies = dict(children)
        require(len(replies) == len(children) and replies.keys() == ({0, 1} if action in OBSERVATIONS else {-1}),
                "Malformed response branches")
        if action == AUDIT:
            counts[f"{name}_audit"] += probability
        for reply, chance, rows in reference._weighted_responses(frame, posterior, action):
            child, gains = reference._step(task, frame, funds, action, reply, rows)
            mass = probability * chance
            for metric, gain in zip(METRICS, gains, strict=True):
                counts[metric] += mass * gain
            spent = COST[action]
            require(gains[6] == spent and (child is None or child[2] == funds - spent),
                    "An action did not debit the frozen global cost")
            counts[f"{name}_cost"] += mass * gains[6]
            if child is not None:
                if child[0] == task:
                    require(child[1].slots == frame.slots - spent, "An action did not debit the local balance")
                else:
                    require(child[1].slots == 5, "Next task did not receive its exact B3 allocation")
                    counts["boundary_mass"] += mass
            visit(child, replies[reply], mass)

    visit((root.task, as_frame(root), root.global_left, joint), tree, Fraction(1))
    require(counts["terminal_mass"] == 1 and counts["boundary_mass"] == (root.task == 0)
            and sum(counts[f"{name}_cost"] for name in TASKS) == counts["cost"], "Budget or probability mass mismatch")
    return tuple(Fraction(counts[metric]) for metric in METRICS), counts


def score(reference, root, joint, tree):
    values, counts = integrate(reference, root, joint, tree)
    require(values == reference.read_tree(root, joint, tree), "Independent whole-tree expectations disagree")
    amounts = dict(zip(METRICS, values, strict=True))
    amounts["utility"], amounts["completed_tasks"], _ = choose_score(values)
    amounts["current_initial_stale"] = sum(p for row in joint for state, p in zip(STATES, row, strict=True)
                                            if state[0] != root.memory)
    amounts["next_initial_stale"] = 1 - amounts["next_memory_valid"]
    for name in TASKS:
        amounts[f"{name}_audit"] = Fraction(counts[f"{name}_audit"])
        amounts[f"{name}_cost"] = Fraction(counts[f"{name}_cost"])
        amounts[f"{name}_missed_revision"] = amounts[f"{name}_initial_stale"] - amounts[f"{name}_correct_revision"]
        require(0 <= amounts[f"{name}_missed_revision"] <= 1, "Invalid missed-revision probability")
    return amounts


def compare_sealed(values, record):
    require(all(values[name] == Fraction(record[name]) for name in (*METRICS, "utility")),
            "A reconstructed original tree does not match the sealed scores")


def prefix_contribution(reference, root, joint, prefix, edit):
    runtime = (0, as_frame(root), root.global_left, joint)
    arrival = Fraction(1)
    for task, action, reply in prefix:
        current, frame, _, posterior = runtime
        require(task == current, "Public trigger path crossed the wrong task boundary")
        chance, rows = next((mass, conditioned) for outcome, mass, conditioned in
                            reference._weighted_responses(frame, posterior, action) if outcome == reply)
        runtime, _ = reference._step(*runtime[:3], action, reply, rows)
        arrival *= chance
    frame = public_frame(runtime)
    require(frame == edit[0] and frame.task == 1, "Trigger reached a different public frame")
    before, after = (integrate(reference, frame, runtime[3], tree)[0] for tree in edit[1:])
    return {"arrival": arrival, "D2_next_completed": before[1], "candidate_next_completed": after[1],
            "conditional_difference": after[1] - before[1], "weighted_difference": arrival * (after[1] - before[1]),
            "D2_utility": choose_score(before)[0], "candidate_utility": choose_score(after)[0]}


def audit_history(cfg, study, rates, key, witness, archive):
    origin = witness["public_origin"]
    root = start_frame(origin, study["budgets"]["B3"])
    steps = origin["current_task"]["steps"]
    require(len(steps) == 1 and steps[0]["action"] == "attempt" and steps[0]["observation"]["result"] == 0
            and root.report == -1 and not root.revised, "Expected the sealed first-failure cut")
    events, tick = historical_events(origin)
    doors = (root.door, cfg.doors[tick])
    signals = study["additional_cue"]["signal_1_percent"]
    local_cap = study["budgets"]["B3"]["next_local_cap"]
    joint, transitions = hierarchy_at_root(cfg, events, tick)
    overall, w2_transitions = known_rate_belief(cfg, rates, origin)
    door_bit = 1 + (root.door == "E")

    def drift(state):
        return state[0] != root.memory and not state[door_bit]

    b_mass = sum(p for state, p in zip(STATES, overall[0], strict=True) if drift(state))
    scopes = {"overall": overall, "B": condition_state(overall, drift)}
    scorers, trees = {}, {}
    results = {scope: {} for scope in SCOPES}
    known_b = {}
    for arm in ARMS[:2]:
        record = archive[key, "hierarchical", arm]
        tree = trees[arm] = sealed_tree(record)
        require(record["frame"] == asdict(root), "Archived continuation has a different public frame")
        reference = scorers[arm] = ReferenceScorer(cfg.emissions, signals[arm], doors, local_cap, w2_transitions)
        for scope, rows in scopes.items():
            results[scope][arm] = score(reference, root, rows, tree)
        compare_sealed(results["overall"][arm], record["common_known_rate_score"]["policy_value_under_known_rate"])
        own = ReferenceScorer(cfg.emissions, signals[arm], doors, local_cap, transitions)
        original_values = own.read_tree(root, joint, tree)
        compare_sealed({**dict(zip(METRICS, original_values, strict=True)), "utility": choose_score(original_values)[0]},
                       record["values"][record["chosen"]])
        if key in (5, 7):
            known = archive[key, "known_rate", arm]
            known_tree = sealed_tree(known)
            known_b[arm] = score(reference, root, scopes["B"], known_tree)
            compare_sealed(known_b[arm], known["same_continuation_conditioned_on_A_or_B"][known["chosen"]]["B"])

    negative_match = None
    if key in (5, 7):
        expected_b = {5: ("-0.462", "-0.570"), 7: ("-0.213", "-0.321")}[key]
        hierarchy_drop = results["B"]["D2"]["next_completed"] - results["B"]["D0"]["next_completed"]
        known_drop = known_b["D2"]["next_completed"] - known_b["D0"]["next_completed"]
        require(tuple(f"{float(100 * x):.3f}" for x in (hierarchy_drop, known_drop)) == expected_b,
                f"Drift-group original baselines differ from the sealed review on key {key}")
        known_d2 = sealed_tree(archive[key, "known_rate", "D2"])
        require(trees["D0"][0] == "probe_other" and trees["D2"][0] == known_d2[0] == PROBE,
                "Unexpected original root action on a trigger key")
        negative_match = dict(trees["D2"][1])[0] == dict(known_d2[1])[0]

    planner = Planner(Contract(cfg.emissions, signals["D2"], doors, local_cap), bridge(joint, transitions))
    candidate = splice_audit(planner, root, trees["D2"])
    hierarchy = ReferenceScorer(cfg.emissions, signals["D2"], doors, local_cap, transitions)
    edits = validate_splice(hierarchy, root, joint, trees["D2"], candidate, key)
    prefixes = [
        {"steps": prefix, "before": asdict(edit[0]),
         **{scope: prefix_contribution(scorers["D2"], root, rows, prefix, edit) for scope, rows in scopes.items()}}
        for prefix, edit in edits.items()
    ]
    trigger_rate = {}
    for scope, rows in scopes.items():
        scores = results[scope]
        scores["candidate"] = score(scorers["D2"], root, rows, candidate)
        old, new = scores["D2"], scores["candidate"]
        require(all(old[name] == new[name] for name in old if name.startswith("current_"))
                and old["next_memory_valid"] == new["next_memory_valid"],
                f"Current task or next-start memory changed on key {key}, {scope}")
        require(sum(p[scope]["weighted_difference"] for p in prefixes)
                == new["next_completed"] - old["next_completed"], f"Prefix completion did not reconcile on key {key}, {scope}")
        require(sum(p[scope]["arrival"] * (p[scope]["candidate_utility"] - p[scope]["D2_utility"]) for p in prefixes)
                == new["utility"] - old["utility"], f"Prefix utility did not reconcile on key {key}, {scope}")
        trigger_rate[scope] = Fraction(sum(p[scope]["arrival"] for p in prefixes))
        require(0 <= trigger_rate[scope] <= 1, f"Invalid trigger mass on key {key}, {scope}")
    if not edits:
        require(trees["D0"] == trees["D2"] == candidate and results["overall"]["D2"]["reference_probe_used"] == 0,
                f"Expected identical no-probe trees on key {key}")
    if negative_match:
        require(results["overall"]["candidate"]["utility"] <= results["overall"]["D2"]["utility"],
                f"Candidate exceeded the known-reference bound on key {key}")
    return {
        "match": key, "public_sha256": witness["public_sha256"], "current_tick": tick, "doors": doors,
        "frame": asdict(root), "carried_version_at_trigger": steps[0]["version"],
        "scope_mass": {"overall": Fraction(1), "B": b_mass}, "trees": {**trees, "candidate": candidate},
        "results": results, "trigger_rate": trigger_rate, "trigger_prefixes": prefixes,
        "negative_subtree_matches_known_optimum": negative_match,
        "original_all_failed_audit_kept": True if edits else None,
        "known_rate_B_next_D2_minus_D0": known_drop if known_b else None,
    }


def long_table(cases):
    for case in cases:
        for scope, results in case["results"].items():
            for metric in results["D0"]:
                old, d2, new = (results[arm][metric] for arm in ARMS)
                unit = ("expected_action_slots" if metric == "cost" or metric.endswith("_cost") else
                        "utility" if metric == "utility" else "expected_completed_tasks" if metric == "completed_tasks"
                        else "probability")
                scale = 100 if unit == "probability" else 1
                yield {"match": case["match"], "scope": scope, "scope_mass": case["scope_mass"][scope],
                       "metric": metric, "absolute_unit": unit, "delta_unit": "percentage_points" if scale == 100 else unit,
                       "D0": old, "D2": d2, "candidate": new, "D2_minus_D0": (d2 - old) * scale,
                       "candidate_minus_D2": (new - d2) * scale, "candidate_minus_D0": (new - old) * scale}


def pack(value):
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, dict):
        return {key: pack(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [pack(item) for item in value]
    return value


def primary_table(cases):
    def show(delta, scale=1):
        return f"{float(delta * scale):+.6f}" if delta else "0"

    lines = [
        "| 公开键 | 触发率总体 / B（%） | B 下一项 D2−D0（pp） | B 下一项候选−D2（pp） | B 下一项候选−D0（pp） | 总体下一项候选−D2 / 候选−D0（pp） | 总效用候选−D2 / 候选−D0 | 总费用候选−D2 / 候选−D0（格） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in cases:
        overall, drift = (case["results"][scope] for scope in SCOPES)
        start, d2, candidate = (drift[arm]["next_completed"] for arm in ARMS)
        cells = [str(case["match"]), " / ".join(f"{float(100 * case['trigger_rate'][s]):.6f}" for s in SCOPES),
                 show(d2 - start, 100), show(candidate - d2, 100), show(candidate - start, 100)]
        for metric, scale in (("next_completed", 100), ("utility", 1), ("cost", 1)):
            cells.append(" / ".join(show(overall["candidate"][metric] - overall[arm][metric], scale)
                                    for arm in ("D2", "D0")))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists")
    study, trial, witnesses, archive = sealed_inputs()
    cfg = Configuration()
    rates = w2_rates(cfg, trial)
    cases = [audit_history(cfg, study, rates, key, witnesses[key], archive) for key in KEYS]
    report = {
        "base_commit": BASE, "protocol_sha256": PROTOCOL_SHA256, "sealed_sha256": SEALED,
        "audit_source_sha256": file_sha(Path(__file__)), "new_worlds": 0, "random_draws": 0,
        "agent_evaluations": 0, "model_requests": 0, "candidates": 1, "historical_decision": "G5_A_PASS",
        "scope": "B is assigned at the original cut and carried through both tasks.",
        "histories": [{name: value for name, value in case.items() if name != "results"} for case in cases],
        "metrics": list(long_table(cases)),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "audit.json", pack(report), pretty=True)
    (args.out / "main-table.md").write_text(primary_table(cases), encoding="utf-8", newline="\n")
    print("G5-B reconciled five sealed histories and one candidate.")
    print(primary_table(cases), end="")


if __name__ == "__main__":
    main()
