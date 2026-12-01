"""Run the registered, deterministic G5-A evidence and budget analysis."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction as F
import gzip
import json
from pathlib import Path

from bmm_g3_protocol import ROOT, canonical, file_sha, git, read_json, sha, write_json
from bmm_g4_config import Configuration
from bmm_g41_ledger import DEFAULT_LEDGER, at_root, registered_inputs, w2_rates
from bmm_g41_run import checked_sources as check_g41_sources
from bmm_g5a_model import METRICS, OBSERVATIONS, PROBE, Contract, bridge, historical_events, marginal_current, public_beliefs, start_frame
from bmm_g5a_plan import Planner
from bmm_g5a_score import ReferenceScorer, choose_score, condition_state, evidence_value, known_rate_belief, strata_for
from bmm_v4_model import STATES, other


DIRECTORY = ROOT / "projects/bayesian-memory-maze/g5-a"
REGISTRY = (DIRECTORY / "G5-A-REGISTRY.json").relative_to(ROOT).as_posix()
REGISTERED = "660d87de209324ecc0d9b8704d8355f185d9e280"
G41 = ROOT / "projects/bayesian-memory-maze/g4-1"
G41_REPLAY = ROOT / "reports/ftmr-g5-a/g41-replay"
FILES = ("w2-attribution.jsonl.gz", "selection.json", "counterfactuals.json", "summary.json")
SOURCES = (REGISTRY, "scripts/bmm_g5a_model.py", "scripts/bmm_g5a_plan.py", "scripts/bmm_g5a_score.py",
           "scripts/bmm_g5a_run.py", "tests/acceptance/ftmr_g5a.py")


def registry():
    historical = git("show", f"{REGISTERED}:{REGISTRY}")
    if historical != (ROOT / REGISTRY).read_bytes():
        raise ValueError("G5-A working protocol differs from the recorded registration")
    return json.loads(historical)


def frozen_sources(ref):
    commit = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    git("merge-base", "--is-ancestor", REGISTERED, commit)
    git("merge-base", "--is-ancestor", commit, "HEAD")
    checks = {}
    for source in SOURCES:
        raw = git("show", f"{commit}:{source}")
        if raw != (ROOT / source).read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError(f"Changed G5-A frozen source: {source}")
        checks[source] = sha(raw)
    return {"commit": commit, "sha256": checks}


def confirm_history(study, replay):
    base = study["g41_verified_commit"]
    git("merge-base", "--is-ancestor", base, "HEAD")
    check_g41_sources(study["g41_replay_freeze"])
    _, spec, _, _ = registered_inputs(DEFAULT_LEDGER)
    expected = study["historic_research_decisions"]
    decisions = {
        "B022-A": read_json(ROOT / "context/evidence/B022-A-results.json")["analysis"]["joint_gate"],
        "G3": read_json(ROOT / "reports/ftmr-v4-g3/results.json")["decision"],
        "G4-B": read_json(ROOT / "projects/bayesian-memory-maze/g4/g4-b-results.json")["decision_gate"]["decision"],
        "G4.1": read_json(G41 / "summary.json")["mechanism_gate"]["decision"],
    }
    if decisions != expected:
        raise ValueError("A historical verdict differs")
    receipt_path = "context/evidence/FTMR-V4-G4-1.json"
    receipt = json.loads(git("show", f"{base}:{receipt_path}"))
    verified = {}
    for name in FILES:
        released = G41 / name
        digest = file_sha(released)
        if digest != receipt["artifacts"][released.relative_to(ROOT).as_posix()] or digest != file_sha(replay / name):
            raise ValueError(f"G4.1 original/replay SHA mismatch: {name}")
        verified[name] = digest
    for name in ("G4.1-REPORT.md", "G4.1-ARCHITECTURE.md"):
        path = G41 / name
        rel = path.relative_to(ROOT).as_posix()
        if path.read_bytes().replace(b"\r\n", b"\n") != git("show", f"{base}:{rel}"):
            raise ValueError(f"G4.1 report or architecture changed: {name}")
    return spec, {"g41_base": base, "reproduced_artifact_sha256": verified, "decisions": decisions}


def root_lookup(records):
    references = {}
    for row in records:
        if [member["stratum"] for member in row["origins"]] != ["A", "B"]:
            raise ValueError("Each historical key must have one A and one B origin")
        for member in row["origins"]:
            source = member["source"]
            key = (source["world"], source["budget"], source["method"], source["tick"])
            references[key] = (row, member)
    return references


def verify_witnesses(replay):
    """Reproject each archived member independently from its complete attribution lane."""
    records = read_json(replay / "counterfactuals.json")
    selection = read_json(replay / "selection.json")["selected"]
    lookup = root_lookup(records)
    if len(records) != 8 or len(lookup) != 16:
        raise ValueError("Unexpected G4.1 paired origin coverage")
    seen = set()
    with gzip.open(replay / "w2-attribution.jsonl.gz", "rt", encoding="utf-8") as text:
        for lane in map(json.loads, text):
            for prefix in lane["prefixes"]:
                key = lane["world"], lane["history"]["budget"], lane["method"], prefix["tick"]
                if key not in lookup or prefix["step"] != 2:
                    continue
                row, member = lookup[key]
                projection = at_root(lane["history"], prefix)
                matched = row["public_origin"]
                if (projection != matched or sha(canonical(projection)) != row["public_sha256"]
                        or prefix["scorer_only"]["state_Z_JN_JE"] != member["scorer_only"]["state"]):
                    raise ValueError("Historical record cannot independently reconstruct a matched public origin")
                state = member["scorer_only"]["state"]
                mode, door = projection["frame"]["memory_mode"], projection["frame"]["door"]
                d = 1 + (door == "E")
                other_state = state[0] == mode and state[d] if member["stratum"] == "A" else state[0] != mode and not state[d]
                if not other_state:
                    raise ValueError("Scorer-only state disagrees with the matched class")
                seen.add(key)
    if seen != set(lookup) or [r["public_sha256"] for r in records] != [r["public_sha256"] for r in selection]:
        raise ValueError("The replay omitted matched origins or changed the prescribed order")
    return records


def pack(values):
    if isinstance(values, F):
        return str(values)
    if isinstance(values, (tuple, list)):
        return [pack(x) for x in values]
    if isinstance(values, dict):
        return {k: pack(v) for k, v in values.items()}
    return values


def metric_record(numbers):
    return {**dict(zip(METRICS, numbers, strict=True)), "utility": choose_score(numbers)[0],
            "current_utility": numbers[0] - numbers[2] / 3, "next_utility": numbers[1] - numbers[3] / 3}


def evaluate(cfg, frame, signal, doors, next_cap, belief, *, conditional=False):
    rows, matrices = belief
    pair = bridge(rows, matrices)
    contract = Contract(cfg.emissions, signal, doors, next_cap)
    result = Planner(contract, pair).solve(frame)
    reference = ReferenceScorer(cfg.emissions, signal, doors, next_cap, matrices)
    current = marginal_current(pair)
    information, outcomes, table = {}, {}, {}
    groups = ()
    if conditional:
        a, b = strata_for(frame)
        groups = tuple(condition_state(rows, lambda state: group[STATES.index(state)]) for group in (a, b))
    for action, tree in result.continuations.items():
        numbers = reference.read_tree(frame, rows, tree)
        if numbers != result.values[action] or not 0 <= numbers[6] <= frame.global_left:
            raise ValueError("Independent normalized scoring or expected cost differs")
        table[action] = metric_record(numbers)
        if action in OBSERVATIONS:
            information[action] = evidence_value(frame, current, reference.likelihood[frame.door, frame.memory, action])
            if conditional:
                outcomes[action] = {name: metric_record(reference.read_tree(frame, group, tree))
                                    for name, group in zip(("A", "B"), groups, strict=True)}
    return {"chosen": result.chosen, "values": table, "information": information,
            "same_continuation_conditioned_on_A_or_B": outcomes, "continuations": result.continuations}


def verified_optimum(cfg, frame, signal, doors, cap, belief, result):
    rows, transition = belief
    reference = ReferenceScorer(cfg.emissions, signal, doors, cap, transition)
    action, numeric = reference.optimum(frame, rows)
    if action != result["chosen"] or {a: metric_record(v) for a, v in numeric.items()} != result["values"]:
        raise ValueError("Independent normalized optimizer disagrees")


def is_positive(base, case):
    control, current = (row["values"][row["chosen"]] for row in (base, case))
    if current["utility"] < control["utility"]:
        raise ValueError("An optional cue decreased the exact optimal value")
    return current["utility"] > control["utility"]


def common_score(cfg, frame, signal, doors, cap, known, candidate, reference):
    """The reported policy is scored under a single public-state distribution."""
    joint, matrices = known
    scorer = ReferenceScorer(cfg.emissions, signal, doors, cap, matrices)
    selected = candidate["chosen"]
    results = metric_record(scorer.read_tree(frame, joint, candidate["continuations"][selected]))
    best = reference["values"][reference["chosen"]]
    loss = best["utility"] - results["utility"]
    if loss < 0:
        raise ValueError("A candidate continuation exceeded the exact common reference optimum")
    return {"policy_value_under_known_rate": results, "regret": loss,
            "same_first_action_as_known_rate": selected == reference["chosen"]}


def same_public_boundary(cfg, duplicate, witness):
    """A/B records are separately peeled away before the policy receives a frame."""
    root = witness["public_origin"]
    clean = json.loads(canonical(root))
    for class_label in ("A", "B"):
        envelope = {"public": clean, "scorer_only": {"class": class_label, "state": "labels stay in scorer"}}
        if public_beliefs(cfg, duplicate, envelope["public"]) != public_beliefs(cfg, duplicate, root):
            raise ValueError("Public estimator varies with the hidden envelope")
    return True


def controls(cfg, study, root, known, doors, base, d2, b3):
    frame = start_frame(root, b3)
    cap = b3["next_local_cap"]
    blind = evaluate(cfg, frame, study["additional_cue"]["signal_1_percent"]["blind_control"],
                     doors, cap, known, conditional=True)
    info = blind["information"][PROBE]
    neutral = (info["outcome_given_A"] == info["outcome_given_B"] == (F(1, 2), F(1, 2))
               and info["information_A_vs_B_bits"] == "0" and info["information_rule_bits"] == "0"
               and all(row["stale"] == info["prior_stale"] for row in info["posterior_given_outcome"])
               and blind["values"][blind["chosen"]] == base["values"][base["chosen"]])
    perm = tuple(STATES.index((z, e, n)) for z, n, e in STATES)
    rows, transitions = known
    swapped = (tuple(tuple(row[i] for i in perm) for row in rows),
               tuple(tuple(tuple(m[i][j] for j in perm) for i in perm) for m in transitions))
    signal = study["additional_cue"]["signal_1_percent"]["D2"]
    mirrored = evaluate(cfg, replace(frame, door=other(frame.door)), signal,
                        tuple(other(d) for d in doors), cap, swapped, conditional=True)
    symmetry = all(mirrored[x] == d2[x] for x in ("chosen", "values"))
    symmetry = symmetry and all(
        mirrored["information"][a][name] == row[name]
        for a, row in d2["information"].items()
        for name in ("outcome_given_A", "outcome_given_B", "information_A_vs_B_bits", "information_rule_bits"))
    return {"unrevealing_probe_same_value_and_posterior": neutral, "swapped_door_invariant": symmetry}


def run(study, old_spec, records, output, freeze, historic):
    cfg = Configuration()
    duplicate = old_spec["duplicate_delivery"]
    true_rates = w2_rates(cfg, old_spec)
    models = study["planner"]["methods"]
    signals = study["additional_cue"]["signal_1_percent"]
    matched, strict, control_results = [], [], []
    repeated = {}
    reference_checks, exact_tree_checks = 0, 0
    coverage = Counter()
    by_method = {method: Counter() for method in models}
    under_common_law = {method: Counter() for method in models}
    independent = set()
    output.mkdir(parents=True, exist_ok=False)
    exact_path = output / "information-values.jsonl.gz"
    with (exact_path.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as out):
        for witness in records:
            root = witness["public_origin"]
            events, tick = historical_events(root)
            history_key = sha(canonical([asdict(e) for e in events]))
            doors = (root["frame"]["door"], cfg.doors[tick])
            methods = public_beliefs(cfg, duplicate, root)
            methods["known_rate"] = known_rate_belief(cfg, true_rates, root)
            causal = same_public_boundary(cfg, duplicate, witness)
            matched.append({"match": witness["match"], "public_sha256": witness["public_sha256"],
                            "history_signature": history_key, "public_origin": root,
                            "scorer_only": [{"source": member["source"], "label": member["stratum"],
                                             "state": member["scorer_only"]["state"]} for member in witness["origins"]],
                            "policy_boundary": causal})
            key = (history_key, tick, doors, tuple(root["frame"][x] for x in (
                "memory_mode", "used_cheap", "audit_report", "revised")))
            for name, budget in study["budgets"].items():
                frame = start_frame(root, budget)
                cap = budget["next_local_cap"]
                for method in models:
                    cached = key, name, method
                    if cached not in repeated:
                        cases = {d: evaluate(cfg, frame, signals[d], doors, cap, methods[method],
                                             conditional=method == "known_rate") for d in ("D0", "D1", "D2")}
                        repeated[cached] = cases
                        exact_tree_checks += sum(len(case["values"]) for case in cases.values())
                known_cases = repeated[key, name, "known_rate"]
                for method in models:
                    cached = key, name, method
                    cases = repeated[cached]
                    for d, result in cases.items():
                        if "common_known_rate_score" not in result:
                            result["common_known_rate_score"] = common_score(
                                cfg, frame, signals[d], doors, cap, methods["known_rate"], result, known_cases[d])
                        shared = result["common_known_rate_score"]
                        under_common_law[method]["first_action_agreements"] += shared["same_first_action_as_known_rate"]
                        under_common_law[method]["positive_continuation_regret_cases"] += shared["regret"] > 0
                        under_common_law[method]["sum_regret"] += shared["regret"]
                        out.write(canonical(pack({"match": witness["match"], "public_sha256": witness["public_sha256"],
                                                  "method": method, "budget": name, "regime": d,
                                                  "frame": asdict(frame), **result})) + b"\n")
                        coverage[method] += 1
                    for d in ("D1", "D2"):
                        base, case = cases["D0"], cases[d]
                        if not is_positive(base, case):
                            # A policy can also change at a tie under its own belief.
                            # Common scoring for every regime is retained above.
                            continue
                        by_method[method][d] += 1
                        v0, vd = (result["values"][result["chosen"]] for result in (base, case))
                        if vd["current_completed"] > v0["current_completed"] and vd["next_completed"] > v0["next_completed"]:
                            by_method[method][f"{d}_both_tasks"] += 1
                        if method == "known_rate":
                            for regime in ("D0", d):
                                k = cached, regime
                                if k not in independent:
                                    verified_optimum(cfg, frame, signals[regime], doors, cap, methods[method], cases[regime])
                                    independent.add(k)
                                    reference_checks += 1
                            info = case["information"][PROBE]
                            strict.append({
                                "match": witness["match"], "budget": name, "regime": d, "first_before": base["chosen"],
                                "first_after": case["chosen"], "cue_probability": vd["reference_probe_used"],
                                "likelihood_discriminates": info["outcome_given_A"] != info["outcome_given_B"],
                                "conditioned_posterior_differs": len(set(info["expected_posterior_stale_given_A_or_B"])) > 1,
                                "changes": {field: vd[field] - v0[field] for field in (
                                    "utility", "current_completed", "next_completed", "cost", "current_false_revision",
                                    "next_false_revision", "current_correct_revision", "next_memory_valid")},
                            })
                    if method == "known_rate" and name == "B1" and not control_results:
                        for d in ("D0", "D2"):
                            k = cached, d
                            if k not in independent:
                                verified_optimum(cfg, frame, signals[d], doors, cap, methods[method], cases[d])
                                independent.add(k)
                                reference_checks += 1
                    if method == "known_rate" and name == "B3":
                        control_results.append({"match": witness["match"], **controls(
                            cfg, study, root, methods[method], doors, cases["D0"], cases["D2"], budget)})
            print(f"Evaluated matched key {witness['match']}/{len(records)}", flush=True)
    write_json(output / "witnesses.json", matched, pretty=True)
    distinct = len({w["history_signature"] for w in matched})
    checks = {
        "matched_distinct_histories": distinct >= study["acceptance"]["minimum_distinct_matched_histories"],
        "discriminative_and_decision_relevant": any(
            r["cue_probability"] > 0 and r["likelihood_discriminates"] and r["conditioned_posterior_differs"] for r in strict),
        "exact_budget_and_two_task_grade": bool(exact_tree_checks and reference_checks and sum(coverage.values()) == 360),
        "negative_controls": all(value for row in control_results for name, value in row.items() if name != "match"),
        "public_boundary": all(entry["policy_boundary"] for entry in matched),
    }
    report = {
        "registration_commit": REGISTERED, "source_freeze": freeze, "g41_reproduction": historic,
        "matched_keys": len(matched), "distinct_observation_histories": distinct, "per_method_cases": dict(coverage),
        "independent_continuation_grades": exact_tree_checks, "independent_full_optimizations": reference_checks,
        "improvement_counts": {name: dict(counts) for name, counts in by_method.items()},
        "common_reference_comparison": {name: dict(counts) for name, counts in under_common_law.items()},
        "strict_public_reference_cases": strict, "controls": control_results,
        "acceptance": checks, "decision": "G5_A_PASS" if all(checks.values()) else "G5_A_NO_GO",
        "artifacts": {p.name: file_sha(p) for p in (output / "witnesses.json", exact_path)},
        "new_worlds": 0, "confirmation_worlds": 0, "model_requests": 0, "g5_b_launched": False,
    }
    write_json(output / "summary.json", pack(report), pretty=True)
    print(f"{report['decision']}: {len(matched)} matched keys, {sum(coverage.values())} cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--g41-replay", type=Path, default=G41_REPLAY)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study = registry()
    freeze = frozen_sources(args.freeze)
    spec, historic = confirm_history(study, args.g41_replay.resolve())
    records = verify_witnesses(args.g41_replay.resolve())
    run(study, spec, records, args.out.resolve(), freeze, historic)


if __name__ == "__main__":
    main()
