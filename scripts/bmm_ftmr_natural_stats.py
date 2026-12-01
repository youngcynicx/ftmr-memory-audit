"""Analyze paired budget specifications and independently replay exact path weights."""

import argparse
from collections import Counter
from fractions import Fraction as F
from math import fsum
from pathlib import Path

import numpy as np

import bmm_ftmr_natural as run
import bmm_w2_risk as w2
import bmm_w2_risk_stats as old
from bmm_g3_protocol import file_sha, read_json, write_json
from bmm_g5a_model import COST, OBSERVATIONS, closes
from bmm_g5b_audit import AUDIT, require
from bmm_v4_model import STATES


BUDGETS = ("fixed_5_10", "natural", "natural_minus_fixed")


def load(output, freeze):
    config, worlds, fixed, cases = run.inputs()
    capture = read_json(output / "capture.json")
    require(capture["provenance"]["freeze"] == freeze and capture["worlds"] == len(worlds)
            and capture["new_worlds"] == capture["model_requests"] == 0
            and all(file_sha(output / filename) == digest for filename, digest in capture["artifacts"].items()),
            "A capture does not match its freeze")
    join = old.read_lines(output / "world-join.jsonl.gz")
    require(len(join) == len(worlds) and all(all(world[key] == value for key, value in saved.items())
                for saved, world in zip(join, worlds, strict=True)), "Archived world join changed")
    natural = {tree["id"]: tree for tree in old.read_lines(output / "natural-trees.jsonl.gz")}
    require(natural.keys() == fixed.keys() and all(
        tree["provenance"] == capture["provenance"] and F(tree["p_B"]) == F(fixed[identity]["p_B"])
        and tree["world_occurrences"] == fixed[identity]["world_occurrences"] for identity, tree in natural.items()),
        "Natural histories changed membership or weights")
    return config, join, fixed, natural, cases


def completion_rows(fixed, natural):
    ids = (None, *fixed)
    weights = np.zeros((len(ids), 2))
    values = np.zeros((len(ids), len(BUDGETS), len(old.CONTRASTS), 2))
    for number, identity in enumerate(ids[1:], 1):
        before, after = fixed[identity], natural[identity]
        weights[number] = 1, float(F(before["p_B"]))
        for k, (_, first, second) in enumerate(old.CONTRASTS):
            for axis, scope in enumerate(w2.SCOPES):
                if not weights[number, axis]:
                    continue
                old_diff, new_diff = (old.change(case, scope, first, second) for case in (before, after))
                values[number, :, k, axis] = [weights[number, axis] * float(d)
                                              for d in (old_diff, new_diff, new_diff - old_diff)]
    return {key: number for number, key in enumerate(ids)}, weights, values


def completion_estimates(worlds, fixed, natural, settings, *, grouped):
    index, weights, values = completion_rows(fixed, natural)
    membership = np.array([index[row["history"]] for row in worlds])
    weights_by_world, values_by_world = weights[membership], values[membership]
    bins = np.bincount(membership, minlength=len(weights))
    if grouped:
        total = bins @ weights
        point = (bins @ values.reshape(len(weights), -1)).reshape(values.shape[1:])
    else:
        total, point = weights_by_world.sum(axis=0), values_by_world.sum(axis=0)
    draws = []
    for indices in old.batches(len(worlds), settings):
        if grouped:
            multiplicity = np.zeros((len(indices), len(weights)), dtype=np.int64)
            np.add.at(multiplicity, (np.arange(len(indices))[:, None], membership[indices]), 1)
            denominators = multiplicity @ weights
            numerators = (multiplicity @ values.reshape(len(weights), -1)).reshape(len(indices), *values.shape[1:])
        else:
            denominators, numerators = weights_by_world[indices].sum(axis=1), values_by_world[indices].sum(axis=1)
        valid = (denominators > 0).all(axis=1)
        draws.append(numerators[valid] / denominators[valid, None, None, :])
    draws = np.concatenate(draws)
    require(total[0] == 313 and total[1] > 0 and len(draws) > 0, "Empty paired natural cohort")
    results = {}
    for k, budget in enumerate(BUDGETS):
        results[budget] = {}
        for j, (label, _, _) in enumerate(old.CONTRASTS):
            tail = settings["family_alpha"] / (4 if j == 0 else 2)
            results[budget][label] = {
                scope: {"estimate": float(point[k, j, axis] / total[axis]),
                        "interval": np.quantile(draws[:, k, j, axis], (tail, 1 - tail)).tolist()}
                for axis, scope in enumerate(w2.SCOPES)
            }
    return results, len(draws), float(total[1])


def summarize(worlds, fixed, natural, settings, freeze, *, grouped=False):
    completion, valid, mass_b = completion_estimates(worlds, fixed, natural, settings, grouped=grouped)
    membership = Counter(row["history"] for row in worlds if row["history"] is not None)
    sample = [natural[row["history"]] for row in worlds if row["history"] is not None]
    frequencies = {}
    for label in ("audit_minus_D2", "D2_minus_D0"):
        n = sum(old.opposition(case, label) for case in sample)
        frequencies[label] = {"worlds": n, "denominator": len(sample),
                              "distinct": sum(old.opposition(case, label) for case in natural.values()),
                              "distinct_denominator": len(natural),
                              "interval": old.wilson(n, len(sample), settings["frequency_alpha"])}
    means = old.mean_scores(sample)
    differences = {name: {scope: {key: arms[first][key] - arms[second][key] for key in arms[first]}
                          for scope, arms in means.items()} for name, first, second in old.CONTRASTS}
    trigger = fsum(float(F(case["trigger_probability"]["overall"])) for case in sample)
    joint = fsum(float(F(case["p_B"]) * F(case["trigger_probability"].get("B", 0))) for case in sample)
    paths = Counter()
    causes = {scope: Counter() for scope in w2.SCOPES}
    releases = {scope: {arm: Counter() for arm in w2.ARMS} for scope in w2.SCOPES}
    for identity, count in membership.items():
        case = natural[identity]
        for name, entries in case["trigger_shift"]["path_counts"].items():
            paths[name] += count * entries
        for scope in w2.SCOPES:
            weight = count * (1 if scope == "overall" else F(case["p_B"]))
            denom = len(sample) if scope == "overall" else mass_b
            for name, difference in case["trigger_shift"]["contributions"].get(scope, {}).items():
                causes[scope][name] += float(weight * F(difference)) / denom
            for arm, values in case["next_local_release"].get(scope, {}).items():
                for cap, probability in values.items():
                    releases[scope][arm][cap] += float(weight * F(probability)) / denom
    for scope in w2.SCOPES:
        old.close_num(fsum(causes[scope].values()), completion["natural_minus_fixed"]["audit_minus_D2"][scope]["estimate"])
    overall, drift = (completion["natural"]["audit_minus_D2"][scope]["interval"] for scope in w2.SCOPES)
    return {
        "freeze": freeze, "parent": run.BASE, "worlds": len(worlds), "eligible": len(sample),
        "distinct_histories": len(natural), "new_worlds": 0, "model_requests": 0,
        "initial_B": {"realized_worlds": sum(row["actual_B"] is True for row in worlds), "weighted_mass": mass_b},
        "completion": completion, "natural_opposing_directions": frequencies, "natural_arm_means": means,
        "natural_other_mean_differences": differences, "natural_next_local_release": releases,
        "natural_trigger": {"overall_probability": trigger / len(sample), "B_probability": joint / mass_b,
                            "p_B_given_trigger": joint / trigger if trigger else None,
                            "positive_worlds": sum(F(case["trigger_probability"]["overall"]) > 0 for case in sample),
                            "positive_distinct": sum(F(case["trigger_probability"]["overall"]) > 0 for case in natural.values())},
        "trigger_shift": {"world_weighted_path_counts": dict(paths), "completion_contributions": causes},
        "bootstrap_valid": valid, "bootstrap_invalid": settings["bootstrap_replicates"] - valid,
        "supports_natural_mean_tradeoff": bool(valid == settings["bootstrap_replicates"]
                                              and overall[0] < overall[1] < 0 < drift[0] < drift[1]),
    }


def path_score(study, contract, root, weight, tree):
    """Traverse unnormalized latent masses with the public budget contract."""
    totals, release_mass = Counter(), Counter()

    def descend(frame, distribution, node):
        if not frame.local:
            require(node is None, "Tree continues after local exhaustion")
            totals["terminal"] += sum(distribution)
            return
        require(node is not None, "Tree misses a permitted continuation")
        action, replies = node
        expected = {0, 1} if action in OBSERVATIONS else {-1}
        require(len(replies) == len(expected) and {reply for reply, _ in replies} == expected,
                "Tree replies differ from the action's finite frame")
        task = ("current", "next")[frame.task]
        total = sum(distribution)
        spent = COST[action]
        totals[f"{task}_cost"] += total * spent
        totals["cost"] += total * spent
        if action == AUDIT:
            totals[f"{task}_audit"] += total
        if action == w2.PROBE:
            totals["reference_probe_used"] += total
        if action == "revise":
            false = sum(p for state, p in zip(STATES, distribution, strict=True) if state[0] == frame.memory)
            totals[f"{task}_false_revision"] += false
            totals[f"{task}_correct_revision"] += total - false
        for reply, child in replies:
            after = contract.after(frame, action, reply)
            require(frame.global_left - after.global_left == frame.local - after.local == spent, "Unbalanced action debit")
            mass = distribution
            if action in OBSERVATIONS:
                row = contract.likelihood_ints(frame, action, reply)
                mass = tuple(p * F(obs, 100) for p, obs in zip(distribution, row, strict=True))
            if action == "attempt" and reply == 1:
                totals[f"{task}_completed"] += sum(mass)
            if not closes(after, action, reply):
                descend(after, mass, child)
            elif frame.task == 0:
                opened = contract.opens_next(after)
                require(opened.local == run.independent_allowance(after.global_left) and opened.report == -1
                        and opened.memory == after.memory and opened.global_left == after.global_left
                        and not opened.revised and not opened.cheap, "Next allowance or evidence expiry differs")
                predicted = old.future_mass(study.matrix, mass)
                release_mass[str(opened.local)] += sum(mass)
                totals["next_memory_valid"] += sum(p for s, p in zip(STATES, predicted, strict=True) if s[0] == opened.memory)
                descend(opened, predicted, child)
            else:
                require(child is None, "Plan continues beyond the two-task horizon")
                totals["terminal"] += sum(mass)

    descend(root, weight, tree)
    require(totals["terminal"] == sum(release_mass.values()) == 1, "Independent traversal lost mass")
    return run.scored_metrics(totals, root, weight), dict(release_mass)


def independent(config, cases, natural):
    study = w2.Study(config)
    contracts = {name: run.NaturalContract(study.cfg.emissions, signal, ("N", "E"), 5)
                 for name, signal in (("D0", None), ("D2", study.d2), ("audit", study.d2))}
    for identity, (prefix, _, root) in cases.items():
        case = natural[identity]
        posterior = old.audit_posterior(study, w2.prefix_events(prefix))
        subset = tuple(w2.is_b(state, root) for state in STATES)
        mass_b = sum(p for p, member in zip(posterior, subset, strict=True) if member)
        require(w2.Frame(**case["public_frame"]) == root and mass_b == F(case["p_B"]),
                "Independent root or B denominator differs")
        weights = {"overall": posterior}
        if mass_b:
            weights["B"] = tuple(p / mass_b if member else F(0) for p, member in zip(posterior, subset, strict=True))
        for scope, weight in weights.items():
            for arm, contract in contracts.items():
                values, allowances = path_score(study, contract, root, weight, case["trees"][arm])
                require(values == {k: F(v) for k, v in case["scores"][scope][arm].items()}
                        and allowances == {k: F(v) for k, v in case["next_local_release"][scope][arm].items()},
                        f"Natural traversal differs for {identity}, {scope}, {arm}")


def compare(first, second):
    if isinstance(first, dict):
        require(first.keys() == second.keys(), "Different analysis fields")
        for key in first:
            compare(first[key], second[key])
    elif isinstance(first, list):
        for a, b in zip(first, second, strict=True):
            compare(a, b)
    elif type(first) is float:
        old.close_num(first, second)
    else:
        require(first == second, "Independent aggregate differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("analyze", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze", required=True)
    args = parser.parse_args()
    freeze = run.freeze_inputs(args.freeze)
    config, worlds, fixed, natural, cases = load(args.out, freeze)
    verify = args.mode == "verify"
    if verify:
        independent(config, cases, natural)
    summary = summarize(worlds, fixed, natural, config["statistics"], freeze, grouped=verify)
    baseline = read_json(run.ARCHIVE / "summary.json")
    compare(summary["completion"]["fixed_5_10"], baseline["next_completion"])
    target = args.out / "summary.json"
    if verify:
        compare(summary, read_json(target))
        write_json(args.out / "independent.json", {"status": "verified", "freeze": freeze, "worlds": len(worlds),
                   "exact_histories": len(cases), "exact_trees": 3 * len(cases), "paired_bootstrap": "verified",
                   "summary_sha256": file_sha(target), "model_requests": 0}, pretty=True)
        print("Natural tree scores, accounts, and grouped world-paired inference independently verified.")
    else:
        write_json(target, summary, pretty=True)
        print(f"Analyzed {summary['eligible']} paired world appearances.")


if __name__ == "__main__":
    main()
