"""Run the registered FTMR G4.1 analysis on the sealed W2 tapes."""

import argparse
from collections import Counter, defaultdict
import gzip
from pathlib import Path

from bmm_g3_protocol import ROOT, canonical, file_sha, git, sha, write_json
from bmm_g4_config import Configuration
from bmm_g41_ledger import DEFAULT_LEDGER, REGISTERED, REGISTRY, phase_one_rows, registered_inputs, w2_rates
from bmm_g41_mechanism import RETRY, VERIFY, eligible_origins, score_matches, select_matches
from bmm_v4_model import STATES


SOURCES = (REGISTRY, "scripts/bmm_g41_belief.py", "scripts/bmm_g41_ledger.py", "scripts/bmm_g41_mechanism.py",
           "scripts/bmm_g41_run.py", "scripts/bmm_g4_reference.py", "tests/acceptance/ftmr_g4_1.py")


def checked_sources(commit):
    commit = git("rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    git("merge-base", "--is-ancestor", REGISTERED, commit)
    git("merge-base", "--is-ancestor", commit, "HEAD")
    digests = {}
    for path in SOURCES:
        reference = git("show", f"{commit}:{path}")
        if (ROOT / path).read_bytes().replace(b"\r\n", b"\n") != reference:
            raise ValueError(f"Changed attribution source: {path}")
        digests[path] = sha(reference)
    return {"commit": commit, "sha256": digests}


def collect_prefix(stats, row, tolerance):
    stats["prefixes"] += 1
    stats["strict_online_weight_effect"] += row["strict_online_weight_effect"]
    stats["different_candidate_adaptive_action"] += row["choices"]["hierarchical"] != row["choices"]["adaptive"]
    interaction = row["latest_observation_factorial"]
    if interaction["net_change_strict_gap"] > tolerance:
        stats[f"latest_observation_{interaction['classification']}"] += 1
        if row["strict_online_weight_effect"]:
            stats[f"latest_observation_{interaction['classification']}_with_frozen_rate_flip"] += 1
    decision = row["local_budget_diagnostic"]
    stats["audit_unavailable"] += not decision["audit_legal"]
    extra = decision["one_extra_slot"]
    if extra is not None:
        stats["extra_slot_evaluable"] += 1
        stats["extra_slot_changes_choice"] += extra["strict_gap"] > tolerance
    scorer = row["scorer_only"]
    q = scorer["known_rate_action_utility"]
    reference = scorer["known_rate_action"]
    for method, chosen in row["choices"].items():
        regret = q[reference] - q[chosen]
        stats[f"{method}_against_known_rate_different_choice"] += chosen != reference
        stats[f"{method}_against_known_rate_strict_regret"] += regret > tolerance
    mode = row["frame"]["memory_mode"]
    fault_index = 1 + (row["frame"]["door"] == "E")
    truth = scorer["state_Z_JN_JE"]
    posterior = row["posterior"]
    rule_mass = posterior["state"]
    reference_mass = scorer["known_rate_state"]
    for name, belief in (("hierarchical", rule_mass), ("known_rate", reference_mass)):
        probability_stale = sum(p for p, state in zip(belief, STATES, strict=True) if state[0] != mode)
        probability_fault = sum(p for p, state in zip(belief, STATES, strict=True) if state[fault_index])
        stats[f"{name}_rule_brier_sum"] += (probability_stale - (truth[0] != mode)) ** 2
        stats[f"{name}_current_fault_brier_sum"] += (probability_fault - truth[fault_index]) ** 2


def phase_one(cfg, study, spec, folder, previous, target):
    totals = defaultdict(Counter)
    origins = []
    coverage = Counter()
    tolerance = study["phase_1"]["strict_utility_tolerance"]
    with (target.open("xb") as file,
          gzip.GzipFile(fileobj=file, mode="wb", filename="", compresslevel=4, mtime=0) as compressed):
        for world, lane in phase_one_rows(folder, cfg, study, spec):
            key = str(lane["history"]["budget"]), lane["method"]
            totals[key]["traces"] += 1
            for row in lane["prefixes"]:
                collect_prefix(totals[key], row, tolerance)
            coverage[lane["world"]] += 1
            origins.extend(eligible_origins(world, lane))
            compressed.write(canonical(lane) + b"\n")
            if coverage[lane["world"]] == 24 and (lane["world"] + 1) % 4 == 0:
                print(f"Reconstructed {lane['world'] + 1}/16 W2 worlds", flush=True)
    if coverage != {i: 24 for i in range(16)}:
        raise ValueError("Incomplete W2 archived roster")
    for method in ("hierarchical", "adaptive"):
        reference = previous["w2"]["prefixes"][method]["comparisons"]["freeze_weights"]
        recomputed = totals["42", method]
        if (recomputed["prefixes"], recomputed["strict_online_weight_effect"]) != (
                reference["prefixes"], reference["strict_in_candidate_model"]):
            raise ValueError("Reconstruction disagrees with the prior independent W2 review")
    group = defaultdict(dict)
    pooled = Counter()
    for (budget, method), values in totals.items():
        group[budget][method] = dict(values)
        pooled.update(values)
    return {"pooled": dict(pooled), "by_budget_method": dict(group), "worlds": len(coverage),
            "trace_count": sum(coverage.values())}, origins


def branch_summary(records, primary_budget=None):
    totals = {}
    for label in ("A", "B"):
        outcomes = [m for row in records for m in row["origins"] if m["stratum"] == label and (
            primary_budget is None or m["source"]["budget"] == primary_budget)]
        summary = {"origins": len(outcomes), "arms": {}, "distinct_worlds": sorted({r["source"]["world"] for r in outcomes})}
        for action in (RETRY, VERIFY):
            bins = {}
            for time in ("immediate", "next_task"):
                scores = [r["branches"][action]["score"][time] for r in outcomes]
                bins[time] = {key: sum(row[key] for row in scores) for key in (
                    "completed", "correct_revisions", "false_revisions", "global_remaining", "local_remaining",
                    "valid_memory_at_start")}
            summary["arms"][action] = bins
        support = []
        for r in outcomes:
            retry, verify = (r["branches"][action]["score"]["immediate"] for action in (RETRY, VERIFY))
            if label == "A":
                explained = retry["completed"] and not verify["completed"] and (
                    retry["attempt_count_after_root"] > verify["attempt_count_after_root"] and not verify["correct_revisions"])
            else:
                explained = verify["completed"] and not retry["completed"] and verify["correct_revisions"] > 0
            if explained:
                support.append(r["source"])
        summary["verify_minus_retry_completion"] = (
            summary["arms"][VERIFY]["immediate"]["completed"] - summary["arms"][RETRY]["immediate"]["completed"])
        summary["traced_support"] = support
        summary["supporting_worlds"] = sorted({r["world"] for r in support})
        totals[label] = summary
    return totals


def gate(records, combined):
    a, b = combined["A"], combined["B"]
    checks = {
        "balanced_nonempty_strata": a["origins"] == b["origins"] > 0,
        "A_retry_advantage": a["verify_minus_retry_completion"] < 0,
        "B_verification_advantage": b["verify_minus_retry_completion"] > 0,
        "A_traced_across_two_worlds": len(a["supporting_worlds"]) >= 2,
        "B_traced_across_two_worlds": len(b["supporting_worlds"]) >= 2,
        "exact_public_projection_and_choice_check": all(
            [member["stratum"] for member in row["origins"]] == ["A", "B"]
            and sha(canonical(row["public_origin"])) == row["public_sha256"] for row in records),
    }
    # Artifact release requires exact reference, information-boundary, and replay checks.
    return {"checks": checks, "decision": "GO_G5_DESIGN_ONLY" if all(checks.values()) else "G4_1_NO_GO"}


def run(folder, target, commit):
    frozen = checked_sources(commit)
    study, spec, seal, previous = registered_inputs(folder)
    cfg = Configuration()
    target.mkdir(parents=True, exist_ok=False)
    datafile = target / "w2-attribution.jsonl.gz"
    attribution, roots = phase_one(cfg, study, spec, folder, previous, datafile)
    matches, support = select_matches(roots, study["phase_2"])
    if 2 * len(matches) > study["phase_2"]["maximum_origins"]:
        raise ValueError("Counterfactual selection exceeds the registered cap")
    selection = {"support": support, "selected": [
        {"public_sha256": a.public_sha256, "budget": a.budget, "tick": a.tick, "worlds": {"A": a.index, "B": b.index},
         "local_remaining": a.root["frame"]["budget"], "global_remaining": a.root["global_remaining"]}
        for a, b in matches]}
    write_json(target / "selection.json", selection, pretty=True)
    records = score_matches(cfg, w2_rates(cfg, spec), spec["duplicate_delivery"], matches)
    write_json(target / "counterfactuals.json", records, pretty=True)
    combined = branch_summary(records)
    summary = {
        "registration_commit": REGISTERED, "analysis_source": frozen, "g4_execution": study["g4_execution"],
        "sealed_worlds_verified": seal["worlds"], "original_W2_worlds": attribution["worlds"],
        "reconstruction": attribution, "mechanism": {
            "matched_public_keys": len(matches), "action_pairs": 2 * len(matches), "branches": 4 * len(matches),
            "distinct_worlds": sorted(set(combined["A"]["distinct_worlds"] + combined["B"]["distinct_worlds"])),
            "unique_world_ticks": len({(origin.index, origin.tick) for pair in matches for origin in pair}),
            "by_condition_pooled": combined, "by_condition_primary_budget": branch_summary(
                records, study["phase_2"]["primary_budget"]),
        },
        "mechanism_gate": gate(records, combined),
        "artifacts": {name: file_sha(target / name) for name in (
            "w2-attribution.jsonl.gz", "selection.json", "counterfactuals.json")},
        "new_worlds": 0, "confirmation_worlds": 0, "model_requests": 0, "g5_executed": False,
    }
    write_json(target / "summary.json", summary, pretty=True)
    print(f"{attribution['pooled']['prefixes']} prefixes, {len(matches)} matched public keys, "
          f"{2 * len(matches)} paired origins; provisional mechanism verdict {summary['mechanism_gate']['decision']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-dir", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--freeze", required=True)
    args = parser.parse_args()
    run(args.ledger_dir.resolve(), args.out.resolve(), args.freeze)


if __name__ == "__main__":
    main()
