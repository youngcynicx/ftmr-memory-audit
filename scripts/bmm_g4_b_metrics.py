"""Scorer-side G4-B metrics and preregistered advancement rules."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from math import ceil, sqrt
from random import Random
from statistics import fmean, median

from bmm_v4_model import ACTION_COST, STATES, marginal
from bmm_v4_world import score


VERIFY = ("probe_other", "lock_test", "rule_audit")
BASELINES = ("dynamic", "adaptive")
TARGET = "hierarchical"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def quantile(kappas, weights, cutoff):
    total = 0.0
    for kappa, weight in zip(kappas, weights, strict=True):
        total += weight
        if total >= cutoff:
            return kappa
    return kappas[-1]


def measure(world, trace, rate_history, cfg, true_kappa, calibration):
    method = trace["method"]
    metrics = score(world, trace, cfg.doors)
    outcomes = Counter({a: 0 for a in ACTION_COST})
    bins = [[0, 0.0, 0] for _ in range(calibration["rule_probability_bin_count"])]
    for task in trace["tasks"]:
        for step in task["steps"]:
            outcomes[step["action"]] += 1
        p = marginal(task["belief_at_start"], 0)
        bin_row = bins[min(len(bins) - 1, int(p * len(bins)))]
        bin_row[0] += 1
        bin_row[1] += p
        bin_row[2] += STATES[world.states[task["tick"]]][0]
    if sum(ACTION_COST[a] * n for a, n in outcomes.items()) != metrics["actions"]:
        raise ValueError("Public action count and independent budget score disagree")
    fields = ("tasks", "completed", "correct_start", "false_revision", "true_revisions",
              "wrong_mapping_uses", "actions", "repair_delay", "first_drift",
              "joint_brier", "rule_brier")
    record = {name: metrics[name] for name in fields}
    record.update(action_counts=dict(outcomes), rule_bins=bins)
    posterior = rate_history[-1]
    if posterior is not None:
        kappas = tuple(map(float, cfg.kappas))
        tail = (1 - float(F(calibration["rate_interval_mass"]))) / 2
        lo, hi = (quantile(kappas, posterior, q) for q in (tail, 1 - tail))
        record["rate"] = {"estimate": sum(k * p for k, p in zip(kappas, posterior, strict=True)),
                          "true": true_kappa, "interval": (lo, hi), "covered": lo <= true_kappa <= hi,
                          "posterior": dict(zip(cfg.names, posterior, strict=True))}
    elif method in ("dynamic", "fixed_prior_mean"):
        fixed = (sum(F(value) for value in cfg.fixed_rates["rule"].values()) if method == "dynamic"
                 else sum(p * k for p, k in zip(cfg.prior, cfg.kappas, strict=True)))
        record["rate"] = {"estimate": float(fixed), "true": true_kappa}
    else:
        record["rate"] = None
    return record


def summarize_rates(rows):
    estimates = [r["rate"] for r in rows]
    if estimates[0] is None:
        return None
    errors = [r["estimate"] - r["true"] for r in estimates]
    report = {"mean_true": fmean(r["true"] for r in estimates), "mean_estimate": fmean(r["estimate"] for r in estimates),
              "bias": fmean(errors), "mae": fmean(map(abs, errors)), "rmse": sqrt(fmean(x * x for x in errors))}
    if "posterior" in estimates[0]:
        report.update(interval_coverage=fmean(r["covered"] for r in estimates),
                      interval_mean_width=fmean(r["interval"][1] - r["interval"][0] for r in estimates),
                      mean_posterior={name: fmean(r["posterior"][name] for r in estimates)
                                      for name in estimates[0]["posterior"]})
    return report


def summarize_arm(rows):
    trials = sum(row["tasks"] for row in rows)
    completions = sum(row["completed"] for row in rows)
    all_tasks = sum(row["completed"] == row["tasks"] for row in rows)
    false = sum(row["false_revision"] for row in rows)
    correct_start = sum(row["correct_start"] for row in rows)
    attempts = {a: sum(row["action_counts"][a] for row in rows) for a in ACTION_COST}
    stale = sum(row["wrong_mapping_uses"] for row in rows)
    used = attempts["attempt"] + attempts["probe_other"]
    cost = sum(row["actions"] for row in rows)
    delays = [row["repair_delay"] for row in rows if row["repair_delay"] is not None]
    drift_worlds = sum(row["first_drift"] is not None for row in rows)
    bins = []
    for group in zip(*(row["rule_bins"] for row in rows), strict=True):
        n, sum_p, positives = map(sum, zip(*group, strict=True))
        bins.append({"count": n, "positive": positives, "mean_prediction": ratio(sum_p, n),
                     "observed_fraction": ratio(positives, n)})
    return {
        "worlds": len(rows), "exposures": trials, "completed": completions, "completion_rate": completions / trials,
        "all_twelve": all_tasks, "all_twelve_rate": all_tasks / len(rows), "false_revisions": false,
        "false_revision_rate": false / trials, "correct_start_opportunities": correct_start,
        "false_revision_per_correct_start": ratio(false, correct_start), "stale_memory_uses": stale,
        "memory_executions": used, "stale_memory_use_rate": ratio(stale, used),
        "true_revisions": sum(row["true_revisions"] for row in rows),
        "first_drift_worlds": drift_worlds, "first_drift_repaired": len(delays),
        "first_drift_right_censored": drift_worlds - len(delays),
        "first_repair_delay_median_tasks": median(delays) if delays else None,
        "first_repair_delay_mean_tasks": fmean(delays) if delays else None,
        "action_counts": attempts, "verifications": sum(attempts[a] for a in VERIFY),
        "total_action_cost": cost, "mean_action_cost": cost / len(rows),
        "joint_brier": fmean(row["joint_brier"] for row in rows), "rule_brier": fmean(row["rule_brier"] for row in rows),
        "rate": summarize_rates(rows), "calibration_rule_bins": bins,
    }


def bootstrap(groups, tasks, spec):
    rng = Random(spec["bootstrap_seed"])
    draws = spec["bootstrap_replicates"]
    endpoints = sorted(sum(sum(rng.choices(group, k=len(group))) for group in groups) for _ in range(draws))
    tail = (1 - F(spec["bootstrap_confidence"])) / 2
    return [endpoints[ceil(q * draws) - 1] / tasks for q in (tail, 1 - tail)]


def paired(rows, budget, baseline, metric, analysis=None):
    by_condition = defaultdict(list)
    total = 0
    for world in rows:
        pair = world["budgets"][str(budget)]
        cand, other = pair[TARGET], pair[baseline]
        if cand["tasks"] != other["tasks"]:
            raise ValueError("Paired methods have different fixed exposure counts")
        by_condition[world["condition"]].append(cand[metric] - other[metric])
        total += cand["tasks"]
    diffs = [d for group in by_condition.values() for d in group]
    net = sum(diffs)
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    return {"worlds": len(diffs), "paired_wins": wins, "paired_ties": len(diffs) - wins - losses,
            "paired_losses": losses, "net_events": net, "exposures": total, "difference": net / total,
            "histogram": dict(sorted(Counter(diffs).items())),
            "bootstrap_95_percent": bootstrap(list(by_condition.values()), total, analysis) if analysis else None}


def aggregate_disagreements(rows):
    result = {}
    for method in rows[0]["same_prefix"]:
        records = [w["same_prefix"][method] for w in rows]
        action_pairs = Counter()
        for record in records:
            action_pairs.update(record["action_pairs"])
        result[method] = {
            "prefixes": sum(r["prefixes"] for r in records),
            "different_actions": sum(r["different_actions"] for r in records),
            "strict_modeled_gains": sum(r["strict_modeled_gains"] for r in records),
            "strict_utility_gain_sum": sum(r["strict_utility_gain_sum"] for r in records),
            "action_pairs": dict(sorted(action_pairs.items())),
        }
    return result


def gates(main, spec, reproducible):
    primary = main["overall"]
    levels = {m: F(primary["arms"][m]["completed"], primary["arms"][m]["exposures"]) for m in BASELINES}
    strongest = max(levels, key=levels.get)
    completion = primary["paired"][strongest]["completion"]
    completion_diff = F(completion["net_events"], completion["exposures"])
    safety = {}
    for method in BASELINES:
        counts = primary["paired"][method]["false_revision"]
        safety[method] = F(counts["net_events"], counts["exposures"]) <= F(spec["safety_margin_max_excess"])
    positive_conditions = [name for name, group in main["by_condition"].items()
                           if all(group["paired"][m]["completion"]["net_events"] > 0 for m in BASELINES)]
    attribution = spec["attribution"]
    positive_ablations = {m: primary["paired"][m]["completion"]["net_events"] > 0
                          for m in attribution["completion_vs_each_of"]}
    strict = primary["same_prefix"][attribution["same_prefix_companion"]]["strict_modeled_gains"]
    checks = {"practical_gain_vs_strongest": completion_diff >= F(spec["primary_margin_vs_strongest"]),
              "positive_gain_vs_fixed": primary["paired"]["dynamic"]["completion"]["net_events"] > 0,
              "positive_gain_vs_adaptive": primary["paired"]["adaptive"]["completion"]["net_events"] > 0,
              "multi_condition_gain": len(positive_conditions) >= spec["min_conditions_with_positive_gain_vs_both"],
              "false_revision_safety": all(safety.values()),
              "online_weight_attribution": all(positive_ablations.values()) and strict >= attribution["min_strict_disagreements"],
              "reproducibility": reproducible}
    decision = "G4_B_GO" if all(checks.values()) else "G4_B_NO_GO"
    return {"decision": decision, "checks": checks, "strongest_baseline": strongest,
            "difference_vs_strongest_exact": str(completion_diff), "safety_by_baseline": safety,
            "gain_conditions": positive_conditions, "positive_vs_rate_ablations": positive_ablations}


def analyze(rows, spec, methods, *, reproducible):
    budgets = (spec["primary_budget"], *spec["sensitivity_budgets"])
    cohorts = {name: [row for row in rows if row["condition"] == name] for name in spec["condition_order"]}
    report = {}
    for budget in budgets:
        def summary(group):
            analysis = spec["analysis"] if budget == spec["primary_budget"] else None
            arm_rows = [row["budgets"][str(budget)] for row in group]
            result = {
                "arms": {m: summarize_arm([row[m] for row in arm_rows]) for m in methods},
                "paired": {m: {"completion": paired(group, budget, m, "completed", analysis if m in BASELINES else None),
                               "false_revision": paired(group, budget, m, "false_revision", analysis if m in BASELINES else None)}
                           for m in methods if m != TARGET},
            }
            if budget == spec["primary_budget"]:
                result["same_prefix"] = aggregate_disagreements(group)
            return result
        report[str(budget)] = {"overall": summary(rows), "by_condition": {c: summary(group) for c, group in cohorts.items()}}
    truth = {c: {"observed_rule_switches": sum(row["truth"]["rule_switches"] for row in group),
                 "tasks_with_current_door_fault": sum(row["truth"]["current_door_faults"] for row in group),
                 "true_kappa": group[0]["truth"]["kappa"]} for c, group in cohorts.items()}
    return {"decision_gate": gates(report[str(budgets[0])], spec, reproducible), "budgets": report,
            "condition_truth": truth}
