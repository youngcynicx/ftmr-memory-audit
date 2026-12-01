"""Analyze the frozen evaluation as paired worlds and independently recount its ledger."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np

from bmm_ftmr_validation import COUNTS, DESIGN, PROBE, check_release, identities, require
from bmm_g3_protocol import file_sha, read_json, write_json
from bmm_g5a_model import COST
from bmm_v4_model import STATES


TASK_RATES = (
    "completed", "probe_uses", "audit_uses", "correct_revision", "false_revision", "missed_revision",
    "stale_start", "repair_opportunity_tasks", "exogenous_switches",
)
PER_WORLD = ("cost", "diagnostic_cost", "prefixes", "stale_prefixes", "repair_opportunity_prefixes")


def recount(states, trace):
    """Derive integer scores from a completed ledger without invoking the runner or planner."""
    totals = Counter(dict.fromkeys(COUNTS, 0))
    versions = trace["versions"]
    for task in trace["tasks"]:
        tick = task["tick"]
        rule = STATES[states[tick]][0]
        start_stale = versions[task["version_before"]]["mode"] != rule
        repaired = False
        opportunities = 0
        totals["exogenous_switches"] += STATES[states[tick - 1]][0] != rule
        totals["stale_start"] += start_stale
        for event in task["steps"]:
            name = event["action"]
            stale = versions[event["version"]]["mode"] != rule
            budget = min(event["global_before"], event["before"])
            opportunities += (budget >= 4 and "rule_audit" in event["legal"]) or (
                budget >= 2 and "revise" in event["legal"])
            totals["prefixes"] += 1
            totals["stale_prefixes"] += stale
            totals["cost"] += COST[name]
            totals["probe_uses"] += name == PROBE
            totals["audit_uses"] += name == "rule_audit"
            if name in (PROBE, "rule_audit", "probe_other", "lock_test"):
                totals["diagnostic_cost"] += COST[name]
            if "revision" in event:
                valid_write = versions[event["revision"]]["mode"] == rule
                require(name == "revise" and valid_write == stale, "Invalid ledger write")
                totals["correct_revision"] += valid_write
                totals["false_revision"] += not valid_write
                repaired |= valid_write
        steps = task["steps"]
        totals["completed"] += bool(steps and steps[-1]["action"] == "attempt"
                                    and steps[-1]["observation"]["result"] == 1)
        totals["repair_opportunity_tasks"] += bool(opportunities)
        totals["repair_opportunity_prefixes"] += opportunities
        totals["missed_revision"] += start_stale and not repaired
    rule, north, east = STATES[states[1]]
    initial_b = rule != versions[0]["mode"] and not (north if trace["tasks"][0]["door"] == "N" else east)
    return {**dict(totals), "tasks": len(trace["tasks"]), "initial_B": int(initial_b),
            "utility_thirds": 3 * totals["completed"] - totals["false_revision"]}


def audit_ledger(path, scores, arms):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for saved, row in zip(map(json.loads, file), scores, strict=True):
            require(saved["world"] == row["world"], "Ledger and score identities differ")
            for arm in arms:
                require(recount(saved["states"], saved["arms"][arm]) == row["arms"][arm],
                        f"Integer outcome recount differs in {row['world']}, {arm}")


def order_quantile(values, probability):
    ordered = sorted(values.tolist())
    left = (len(ordered) - 1) * probability
    bottom = int(left)
    part = left - bottom
    return ordered[bottom] + part * (ordered[min(bottom + 1, len(ordered) - 1)] - ordered[bottom])


def paired_intervals(matrix, coefficient, statistics, tasks):
    strata, size, _ = matrix.shape
    differences = matrix @ coefficient.T
    boot = np.zeros((statistics["bootstrap_replicates"], len(coefficient)), dtype=np.int64)
    independent = np.zeros_like(boot)
    rng = np.random.default_rng(statistics["bootstrap_seed"])
    for arm_counts, contrasts in zip(matrix, differences, strict=True):
        indices = rng.integers(0, size, size=(len(boot), size))
        boot += contrasts[indices].sum(axis=1)
        frequencies = np.zeros(indices.shape, dtype=np.int64)
        np.add.at(frequencies, (np.arange(len(boot))[:, None], indices), 1)
        independent += (frequencies @ arm_counts) @ coefficient.T
    require(np.array_equal(boot, independent), "Resample-index and frequency analyses disagree")
    divisor = strata * size * tasks
    alpha = statistics["family_alpha"] / (2 * len(coefficient))
    quantiles = (alpha, 1 - alpha)
    intervals = np.quantile(boot / divisor, quantiles, axis=0).T
    for interval, column in zip(intervals, boot.T, strict=True):
        check = [order_quantile(column, probability) / divisor for probability in quantiles]
        require(max(abs(a - b) for a, b in zip(interval, check, strict=True)) < 1e-14,
                "Percentile and independent order-statistic audit differ")
    return differences, intervals


def arm_summary(rows, tasks):
    result = {metric: sum(row[metric] for row in rows) / (len(rows) * tasks) for metric in TASK_RATES}
    result.update({metric: sum(row[metric] for row in rows) / len(rows) for metric in PER_WORLD})
    result["utility"] = sum(row["utility_thirds"] for row in rows) / (3 * len(rows))
    stale = sum(row["stale_start"] for row in rows)
    missed = sum(row["missed_revision"] for row in rows)
    result.update(stale_start_exposures=stale, missed_revision_events=missed,
                  missed_per_stale_start=missed / stale if stale else None)
    return result


def analyze(design, scores):
    arms = list(design["arms"])
    labels = design["conditions"]
    size = design["worlds_per_condition"]["evaluation"]
    tasks = len(design["task_doors"])
    contrasts = {**design["primary"], **design["component"]}
    groups = {label: [row for row in scores if row["world"]["condition"] == label] for label in labels}
    matrix = np.array([[[row["arms"][arm]["completed"] for arm in arms] for row in groups[label]]
                       for label in labels], dtype=np.int64)
    coefficient = np.array([[values.get(arm, 0) for arm in arms] for values in contrasts.values()], dtype=np.int64)
    differences, intervals = paired_intervals(matrix, coefficient, design["statistics"], tasks)
    output = {}
    denominator = size * tasks * len(labels)
    for index, (name, weights) in enumerate(contrasts.items()):
        totals, interval = differences[:, :, index], intervals[index]
        checked = sum(Fraction(sum(sum(weights.get(arm, 0) * row["arms"][arm]["completed"] for arm in arms)
                                   for row in groups[label]), size * tasks * len(labels)) for label in labels)
        exact = Fraction(int(totals.sum()), denominator)
        require(checked == exact, "Independent integer contrasts do not reconcile")
        output[name] = {
            "estimate": float(exact), "exact": str(exact), "interval": interval.tolist(),
            "by_stratum": {label: int(row.sum()) / (size * tasks) for label, row in zip(labels, totals, strict=True)},
            "positive_worlds": int(np.count_nonzero(totals > 0)), "negative_worlds": int(np.count_nonzero(totals < 0)),
            "zero_worlds": int(np.count_nonzero(totals == 0)),
            "status": "positive" if interval[0] > 0 else "negative" if interval[1] < 0 else "unresolved",
        }
    summaries = {arm: arm_summary([row["arms"][arm] for row in scores], tasks) for arm in arms}
    metrics = (*TASK_RATES, *PER_WORLD, "utility")
    descriptive = {name: {metric: sum(weight * summaries[arm][metric] for arm, weight in weights.items())
                          for metric in metrics} for name, weights in contrasts.items()}
    within_b = {label: [row for row in group if row["arms"][arms[0]]["initial_B"]] for label, group in groups.items()}
    first_b = [row for group in within_b.values() for row in group]
    return {
        "worlds": len(scores), "sequences": len(scores) * len(arms), "tasks_per_sequence": tasks,
        "interval_family": output, "arms": summaries,
        "arms_by_stratum": {key: {arm: arm_summary([row["arms"][arm] for row in rows], tasks) for arm in arms}
                            for key, rows in groups.items()},
        "descriptive_paired_effects": descriptive,
        "diagnosis_q0_descriptive": summaries["H2-R0"]["completed"] - summaries["H0-R0"]["completed"],
        "initial_B": {"worlds_by_stratum": {label: len(group) for label, group in within_b.items()},
                      "descriptive": {arm: arm_summary([row["arms"][arm] for row in first_b], tasks)
                                      for arm in arms} if first_b else None},
        "statistics": design["statistics"], "independent_score_recount": True,
        "independent_interval_recount": True, "model_requests": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--freeze", required=True)
    args = parser.parse_args()
    started = monotonic()
    path = args.evaluation
    results_path = path / "analysis.json"
    require(not results_path.exists(), "The fixed evaluation has already been analyzed")
    freeze = check_release(args.freeze)
    design = read_json(DESIGN)
    capture, replay = (read_json(path / name) for name in ("capture.json", "replay.json"))
    require(capture["split"] == "evaluation" and capture["freeze"] == replay["freeze"] == freeze
            and capture["worlds"] == replay["worlds"] == 256 and capture["sequences"] == replay["sequences"] == 1536
            and replay["status"] == "verified", "Evaluation or replay receipt is incomplete")
    scores_path, ledger_path = path / "world-scores.json", path / "ledger.jsonl.gz"
    require(file_sha(scores_path) == capture["scores_sha256"] and file_sha(ledger_path) == capture["ledger_sha256"],
            "Digest differs from sealed evaluation")
    score_data = read_json(scores_path)
    require(score_data["provenance"]["freeze"] == freeze, "Score data does not use the committed freeze")
    scores = score_data["worlds"]
    require([(row["world"]["condition"], row["world"]["index"]) for row in scores] == identities(design, "evaluation"),
            "Expected every frozen world in order")
    for row in scores:
        require(set(row["arms"]) == set(design["arms"]), "Incomplete paired world")
        require(all(scores["tasks"] == 12 for scores in row["arms"].values())
                and len({scores["initial_B"] for scores in row["arms"].values()}) == 1
                and len({scores["exogenous_switches"] for scores in row["arms"].values()}) == 1, "Wrong world denominator")
    audit_ledger(ledger_path, scores, design["arms"])
    report = analyze(design, scores)
    report.update(freeze=freeze, score_sha256=capture["scores_sha256"], ledger_sha256=capture["ledger_sha256"],
                  numpy_version=np.__version__, elapsed_seconds=monotonic() - started)
    write_json(results_path, report, pretty=True)
    for label, item in report["interval_family"].items():
        low, high = item["interval"]
        print(f"{label}: {100 * item['estimate']:+.4f} pp [{100 * low:+.4f}, {100 * high:+.4f}] {item['status']}")


if __name__ == "__main__":
    main()
