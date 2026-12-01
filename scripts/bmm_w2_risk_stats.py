"""World-level W2 inference and a separate ledger-based verification path."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
import json
from math import fsum, isclose, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from bmm_ftmr_planner import Task, closed as prefix_closed
from bmm_ftmr_validation import reveal
from bmm_g3_protocol import canonical, file_sha, read_json, sha, write_json
from bmm_g5a_model import COST, OBSERVATIONS, PROBE, Frame, closes
from bmm_v4_model import STATES, Observation
from bmm_v4_world import claim_version
from bmm_w2_risk import ARMS, MANIFEST, SCOPES, Study, freeze_inputs, require, roster


CONTRASTS = (("audit_minus_D2", "audit", "D2"), ("D2_minus_D0", "D2", "D0"), ("audit_minus_D0", "audit", "D0"))
FLOW = ("eligible", "first_attempt_success", "other_first_action", "insufficient_global_after_failure", "no_action")


def read_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def load(output, freeze):
    receipt = read_json(output / "capture.json")
    require(receipt["provenance"]["freeze"] == freeze and receipt["provenance"]["manifest_sha256"] == file_sha(MANIFEST)
            and all(file_sha(output / label) == digest for label, digest in receipt["artifacts"].items()),
            "Captured rows do not match the freeze")
    worlds = read_lines(output / "world-ledger.jsonl.gz")
    histories = {one["id"]: one for one in read_lines(output / "history-ledger.jsonl.gz")}
    require([row["index"] for row in worlds] == list(range(receipt["worlds"])) and len(histories) == receipt["distinct_histories"]
            and all(row["provenance"] == receipt["provenance"] for row in (*worlds, *histories.values())),
            "Wrong world or history records")
    appearances = Counter(row["history"] for row in worlds if row["history"] is not None)
    require(appearances == Counter({identity: item["world_occurrences"] for identity, item in histories.items()})
            and sum(appearances.values()) == receipt["eligible"], "World-to-history join did not reconcile")
    return receipt, worlds, histories


def change(history, scope, treatment, comparison, metric="next_completed"):
    scores = history["scores"][scope]
    return F(scores[treatment][metric]) - F(scores[comparison][metric])


def wilson(successes, size, alpha):
    if not size:
        return None
    critical = NormalDist().inv_cdf(1 - alpha / 2)
    proportion = successes / size
    denominator = 1 + critical ** 2 / size
    center = (proportion + critical ** 2 / (2 * size)) / denominator
    radius = critical * sqrt(proportion * (1 - proportion) / size + critical ** 2 / (4 * size ** 2)) / denominator
    return [center - radius if successes else 0.0, center + radius if successes != size else 1.0]


def opposition(history, which):
    if not F(history["p_B"]):
        return False
    if which == "audit_minus_D2":
        return change(history, "overall", "audit", "D2") < 0 < change(history, "B", "audit", "D2")
    return change(history, "B", "D2", "D0") < 0 < change(history, "overall", "D2", "D0")


def batches(size, settings):
    rng = np.random.default_rng(settings["bootstrap_seed"])
    total, batch = settings["bootstrap_replicates"], settings["bootstrap_batch"]
    for offset in range(0, total, batch):
        yield rng.integers(0, size, size=(min(batch, total - offset), size))


def samples(histories, settings):
    weights = np.zeros((len(histories), 2))
    values = np.zeros((len(histories), len(CONTRASTS), 2))
    for index, history in enumerate(histories):
        if history is None:
            continue
        weights[index] = 1, float(F(history["p_B"]))
        for column, (_, treatment, comparison) in enumerate(CONTRASTS):
            for axis, scope in enumerate(SCOPES):
                if weights[index, axis]:
                    values[index, column, axis] = weights[index, axis] * float(change(history, scope, treatment, comparison))
    replicates = []
    for indices in batches(len(histories), settings):
        denominators = weights[indices].sum(axis=1)
        valid = np.all(denominators > 0, axis=1)
        numerators = values[indices].sum(axis=1)[valid]
        replicates.append(numerators / denominators[valid, None, :])
    return weights.sum(axis=0), values.sum(axis=0), np.concatenate(replicates, axis=0)


def mean_scores(eligible):
    means = {}
    for scope in SCOPES:
        weights = [1 if scope == "overall" else float(F(item["p_B"])) for item in eligible]
        denominator = fsum(weights)
        if not denominator:
            means[scope] = None
            continue
        have_scores = [(weight, item["scores"][scope]) for item, weight in zip(eligible, weights, strict=True) if weight]
        metrics = have_scores[0][1]["D0"]
        means[scope] = {
            arm: {metric: fsum(weight * float(F(scores[arm][metric])) for weight, scores in have_scores) / denominator
                  for metric in metrics}
            for arm in ARMS
        }
    return means


def analyze(worlds, history_map, settings):
    history_rows = [history_map.get(world["history"]) for world in worlds]
    eligible = [history for history in history_rows if history is not None]
    denominators, numerators, replicates = samples(history_rows, settings)
    looked = {}
    for index, (label, _, _) in enumerate(CONTRASTS):
        tail = settings["family_alpha"] / (4 if index == 0 else 2)
        looked[label] = {}
        for axis, scope in enumerate(SCOPES):
            values = replicates[:, index, axis]
            looked[label][scope] = {
                "estimate": float(numerators[index, axis] / denominators[axis]) if denominators[axis] else None,
                "interval": np.quantile(values, (tail, 1 - tail)).tolist() if len(values) else None,
            }
    frequencies = {}
    for label in ("audit_minus_D2", "D2_minus_D0"):
        count = sum(opposition(item, label) for item in eligible)
        frequencies[label] = {"count": count, "denominator": len(eligible),
                              "distinct_count": sum(opposition(item, label) for item in history_map.values()),
                              "distinct_denominator": len(history_map),
                              "interval": wilson(count, len(eligible), settings["frequency_alpha"])}
    trigger = fsum(float(F(item["trigger_probability"]["overall"])) for item in eligible)
    joint = fsum(float(F(item["p_B"]) * F(item["trigger_probability"].get("B", 0))) for item in eligible)
    overall_ci, b_ci = (looked["audit_minus_D2"][scope]["interval"] for scope in SCOPES)
    supported = (len(replicates) == settings["bootstrap_replicates"] and overall_ci is not None and b_ci is not None
                 and overall_ci[0] < overall_ci[1] < 0 < b_ci[0] < b_ci[1])
    arms = mean_scores(eligible)
    differences = {
        label: {
            scope: {metric: pair[treatment][metric] - pair[comparison][metric] for metric in pair[treatment]} if pair else None
            for scope, pair in arms.items()
        }
        for label, treatment, comparison in CONTRASTS
    }
    flow = Counter(row["status"] for row in worlds)
    first_actions = Counter(row["prefix"]["tasks"][-1]["steps"][0]["action"] for row in worlds
                            if row["status"] == "other_first_action")
    natural = {balance: Counter(str(row["natural"][balance]) for row in worlds if row["history"] is not None)
               for balance in ("local", "global")}
    return {
        "worlds": len(worlds), "eligible": len(eligible), "distinct_histories": len(history_map),
        "flow": {name: flow[name] for name in FLOW}, "other_first_actions": dict(first_actions),
        "natural_balance": {name: dict(counts) for name, counts in natural.items()},
        "initial_B": {"realized_worlds": sum(row["actual_B"] is True for row in worlds),
                      "weighted_mass": float(denominators[1]),
                      "zero_mass_worlds": sum(not F(item["p_B"]) for item in eligible)},
        "next_completion": looked, "opposing_directions": frequencies,
        "trigger": {"positive_worlds": sum(F(item["trigger_probability"]["overall"]) > 0 for item in eligible),
                    "positive_distinct_histories": sum(F(item["trigger_probability"]["overall"]) > 0 for item in history_map.values()),
                    "overall_probability": trigger / len(eligible) if eligible else None,
                    "B_probability": joint / float(denominators[1]) if denominators[1] else None,
                    "p_B_given_trigger": joint / trigger if trigger else None,
                    "weighted_mass": trigger, "B_and_trigger_mass": joint},
        "negative_subtree_comparison": dict(Counter(item["negative_subtree_comparison"] for item in eligible)),
        "arm_means": arms, "other_mean_differences": differences,
        "bootstrap_valid": len(replicates), "bootstrap_invalid": settings["bootstrap_replicates"] - len(replicates),
        "supports_average_tradeoff": bool(supported), "model_requests": 0,
    }


def verify_prefix(study, world_row, key):
    """Replay the evidence addresses and the actual account, without calling a planner."""
    world = study.world(key)
    prefix = world_row["prefix"]
    versions = prefix["versions"]
    acquired = world.acquired()
    require(acquired == prefix["acquired"] and versions[0] == claim_version(
        0, 0, 0, (door["evidence_id"] for door in acquired["doors"])), "Invalid certified memory")
    funds, version, public_events = 42, 0, []
    for tick, task in enumerate(prefix["tasks"], 1):
        door = study.cfg.doors[tick - 1]
        remaining_tasks = 13 - tick
        local = min(funds, min(5, (funds + remaining_tasks - 1) // remaining_tasks) + 1)
        require((task["tick"], task["door"], task["allocated"], task["global_before"], task["version_before"])
                == (tick, door, local, funds, version), "Invalid real start release")
        frame = Task(door, local, versions[version]["mode"])
        occurrences, report = Counter(), None
        terminal = not local
        for index, step in enumerate(task["steps"], 1):
            action = step["action"]
            require(not terminal and (tick < 4 or index == 1) and step["before"] == frame.budget
                    and step["global_before"] == funds and step["version"] == version
                    and tuple(step["legal"]) == frame.legal() and action in frame.legal(), "Illegal prefix decision")
            outcome = -1
            if action in OBSERVATIONS:
                occurrences[action] += 1
                obs = Observation(**step["observation"])
                require(obs == reveal(world, tick, frame, action, occurrences[action], index, [50] * 4),
                        "Incorrect prefix observation address")
                public_events.append(obs)
                outcome = obs.result
                if action == "rule_audit":
                    report = obs
            if action == "revise":
                require(report is not None and report.tick == tick and report.result == frame.audit_report,
                        "Revision without a fresh report")
                version += 1
                require(step["revision"] == version and versions[version] == claim_version(
                    version, report.result, tick, (report.evidence_id,)), "Incorrect revision provenance")
            funds -= COST[action]
            frame = frame.after(action, outcome)
            require(funds >= frame.budget >= 0 and (step["after"], step["global_after"]) == (frame.budget, funds),
                    "Prefix debit differs")
            terminal = prefix_closed(frame, action, outcome)
        require((tick == 4 or terminal) and (task["global_after"], task["version_after"]) == (funds, version),
                "Incorrect prefix termination")
    require(len(prefix["tasks"]) == 4 and version == len(versions) - 1
            and len(public_events) == len({event.evidence_id for event in public_events})
            and world_row["natural"] == {"global": funds, "local": frame.budget}, "Natural cut balances differ")
    steps = prefix["tasks"][-1]["steps"]
    if not steps:
        expected = "no_action"
    elif steps[0]["action"] != "attempt":
        expected = "other_first_action"
    elif steps[0]["observation"]["result"] == 1:
        expected = "first_attempt_success"
    else:
        expected = "insufficient_global_after_failure" if funds < 10 else "eligible"
    require(expected == world_row["status"], "Cut classification changed")
    if expected == "eligible":
        rule, north, _ = STATES[world.states[4]]
        require(world_row["history"] == sha(canonical(prefix))
                and world_row["actual_B"] == (rule != frame.memory_mode and north == 0),
                "Exact prefix identity or private B label differs")
        return Frame(0, "N", 5, 10, frame.memory_mode), public_events
    require(world_row["history"] is None and world_row["actual_B"] is None, "Excluded world gained a history")
    return None


def future_mass(matrix, distribution):
    return tuple(sum(mass * value for mass, value in zip(distribution, column, strict=True))
                 for column in zip(*matrix, strict=True))


def audit_posterior(study, events, final_tick=4):
    posterior = (F(1), *(F(0) for _ in STATES[1:]))
    for tick in range(1, final_tick + 1):
        posterior = future_mass(study.matrix, posterior)
        for obs in events:
            if obs.tick == tick:
                emission = ((F(1, 2),) * len(STATES) if obs.action == PROBE else study.truth_model.likelihood(obs))
                posterior = tuple(a * b for a, b in zip(posterior, emission, strict=True))
    mass = sum(posterior)
    return tuple(value / mass for value in posterior)


def path_scores(study, root, contract, reference, weight, tree):
    """Sum unconditional state masses down a legal tree, independently of normalized scoring."""
    totals = Counter()
    tasks = ("current", "next")
    totals["current_initial_stale"] = sum(p for state, p in zip(STATES, weight, strict=True) if state[0] != root.memory)

    def follow(frame, node, distribution):
        action, children = node
        label, mass = tasks[frame.task], sum(distribution)
        require(frame.local <= frame.global_left and action in contract.legal(frame), "Illegal continuation debit or permission")
        totals[f"{label}_cost"] += mass * COST[action]
        if action == "rule_audit":
            totals[f"{label}_audit"] += mass
        if action == "revise":
            false = sum(p for state, p in zip(STATES, distribution, strict=True) if state[0] == frame.memory)
            totals[f"{label}_false_revision"] += false
            totals[f"{label}_correct_revision"] += mass - false
        if action == PROBE:
            totals["reference_probe_used"] += mass
        for reply, child in children:
            following = contract.after(frame, action, reply)
            require(frame.local - following.local == frame.global_left - following.global_left == COST[action],
                    "Suffix costs do not balance")
            branch = distribution
            if action in OBSERVATIONS:
                row = reference.likelihood[frame.door, frame.memory, action][reply]
                branch = tuple(value * likelihood for value, likelihood in zip(distribution, row, strict=True))
            if action == "attempt" and reply == 1:
                totals[f"{label}_completed"] += sum(branch)
            if not closes(following, action, reply):
                follow(following, child, branch)
            elif not frame.task:
                next_task = contract.opens_next(following)
                require(next_task.local == 5 and next_task.report == -1 and not next_task.revised,
                        "Wrong next allowance or expired report")
                predicted = future_mass(study.matrix, branch)
                totals["next_memory_valid"] += sum(p for state, p in zip(STATES, predicted, strict=True)
                                                   if state[0] == next_task.memory)
                follow(next_task, child, predicted)
            else:
                require(child is None, "Policy extended a terminal branch")
                totals["terminal"] += sum(branch)

    follow(root, tree, weight)
    require(totals["terminal"] == 1, "Unnormalized traversal lost probability")
    totals["next_initial_stale"] = 1 - totals["next_memory_valid"]
    for label in tasks:
        totals[f"{label}_missed_revision"] = totals[f"{label}_initial_stale"] - totals[f"{label}_correct_revision"]
    totals["cost"] = totals["current_cost"] + totals["next_cost"]
    totals["completed_tasks"] = totals["current_completed"] + totals["next_completed"]
    totals["utility"] = totals["completed_tasks"] - F(totals["current_false_revision"] + totals["next_false_revision"], 3)
    return totals


def verify_history(study, root, events, history):
    contracts, references = study.suffix(("N", "E"))
    posterior = audit_posterior(study, events)
    in_b = tuple(state[0] != root.memory and state[1] == 0 for state in STATES)
    mass = sum(value for value, member in zip(posterior, in_b, strict=True) if member)
    require(root == Frame(**history["public_frame"]) and mass == F(history["p_B"]), "Independent history posterior differs")
    scopes = {"overall": posterior}
    if mass:
        scopes["B"] = tuple(value / mass if member else F(0)
                            for value, member in zip(posterior, in_b, strict=True))
    require(scopes.keys() == history["scores"].keys(), "Wrong zero-B handling")
    for scope, weight in scopes.items():
        accounts = history["scores"][scope]
        for arm in ARMS:
            base = "D0" if arm == "D0" else "D2"
            expected = path_scores(study, root, contracts[base], references[base], weight, history["trees"][arm])
            require(all(expected[name] == F(value) for name, value in accounts[arm].items()),
                    f"Unnormalized path score disagrees for {history['id']}, {scope}, {arm}")
        parts = history["trigger_prefixes"]
        require(sum(F(part[scope]["arrival"]) for part in parts) == F(history["trigger_probability"][scope])
                and sum(F(part[scope]["arrival"]) * F(part[scope]["conditional_difference"]) for part in parts)
                == change(history, scope, "audit", "D2"), "Exact trigger weights do not reconcile")


def close_num(expected, observed):
    if expected is None or observed is None:
        require(expected is observed, "Undefined statistical value differs")
    else:
        require(isclose(expected, observed, rel_tol=1e-11, abs_tol=1e-13), "Statistical recalculate differs")


def verify_summary(config, worlds, histories, summary):
    settings = config["statistics"]
    counts = Counter(row["history"] for row in worlds)
    eligible = [(key, weight, item) for key, item in histories.items() if (weight := counts[key])]
    weights = [(key, occurrences, float(F(item["p_B"])), item) for key, occurrences, item in eligible]
    totals = (sum(weight for _, weight, _, _ in weights), fsum(weight * b for _, weight, b, _ in weights))
    require(summary["eligible"] == totals[0] and summary["distinct_histories"] == len(weights)
            and summary["worlds"] == len(worlds)
            and sum(summary["flow"].values()) == len(worlds)
            and all(summary["flow"][label] == sum(row["status"] == label for row in worlds) for label in FLOW)
            and summary["other_first_actions"] == dict(Counter(
                row["prefix"]["tasks"][-1]["steps"][0]["action"] for row in worlds if row["status"] == "other_first_action"))
            and summary["initial_B"]["realized_worlds"] == sum(row["actual_B"] is True for row in worlds)
            and summary["initial_B"]["zero_mass_worlds"] == sum(weight for _, weight, b, _ in weights if not b),
            "Recounted flow or label frequencies differ")
    close_num(totals[1], summary["initial_B"]["weighted_mass"])
    for key in ("local", "global"):
        independent = Counter(str(row["natural"][key]) for row in worlds if row["history"] is not None)
        require(summary["natural_balance"][key] == dict(independent), "Recounted natural balances differ")
    for scope, axis in (("overall", 0), ("B", 1)):
        if not totals[axis]:
            require(summary["arm_means"][scope] is None, "Unscorable scope has means")
            continue
        for arm, metrics in summary["arm_means"][scope].items():
            for metric, value in metrics.items():
                reconstructed = fsum(n * (b if axis else 1) * float(F(h["scores"][scope][arm][metric]))
                                     for _, n, b, h in weights if not axis or b)
                close_num(reconstructed / totals[axis], value)

    order = {key: idx for idx, key in enumerate((None, *histories))}
    grouped = np.array([order[row["history"]] for row in worlds])
    denoms = np.zeros((len(order), 2))
    contributions = np.zeros((len(order), len(CONTRASTS), 2))
    for key, _, b, item in weights:
        denoms[order[key]] = 1, b
        for axis, scope in enumerate(SCOPES):
            for column, (_, first, second) in enumerate(CONTRASTS):
                if not axis or b:
                    exact = F(item["scores"][scope][first]["next_completed"]) - F(item["scores"][scope][second]["next_completed"])
                    contributions[order[key], column, axis] = float(exact) * (b if axis else 1)
    verified = []
    for indices in batches(len(worlds), settings):
        freq = np.zeros((len(indices), len(order)), dtype=np.int64)
        np.add.at(freq, (np.arange(len(indices))[:, None], grouped[indices]), 1)
        denominators = freq @ denoms
        good = (denominators > 0).all(axis=1)
        sums = (freq @ contributions.reshape(len(order), -1)).reshape(len(indices), len(CONTRASTS), 2)
        verified.append(sums[good] / denominators[good, None, :])
    verified = np.concatenate(verified, axis=0)
    require(len(verified) == summary["bootstrap_valid"]
            and settings["bootstrap_replicates"] - len(verified) == summary["bootstrap_invalid"],
            "Grouped bootstrap valid draw count differs")
    for index, (label, treatment, comparison) in enumerate(CONTRASTS):
        tail = settings["family_alpha"] / (4 if index == 0 else 2)
        for axis, scope in enumerate(SCOPES):
            output = summary["next_completion"][label][scope]
            independent = fsum(n * contributions[order[key], index, axis] for key, n, _, _ in weights)
            close_num(independent / totals[axis] if totals[axis] else None, output["estimate"])
            for metric, observed in (summary["other_mean_differences"][label][scope] or {}).items():
                direct = fsum(n * (b if axis else 1) * float(F(item["scores"][scope][treatment][metric])
                              - F(item["scores"][scope][comparison][metric])) for _, n, b, item in weights if not axis or b)
                close_num(direct / totals[axis], observed)
            if len(verified):
                sorted_draws = sorted(verified[:, index, axis])
                for observed, p in zip(output["interval"], (tail, 1 - tail), strict=True):
                    position = (len(verified) - 1) * p
                    left = int(position)
                    before, after = sorted_draws[left], sorted_draws[min(left + 1, len(verified) - 1)]
                    close_num(before + (position - left) * (after - before), observed)
            else:
                require(output["interval"] is None, "Invalid bootstrap interval")

    for label, treatment, comparison in CONTRASTS[:2]:
        good_histories = []
        for key, _, b, history in weights:
            if not b:
                continue
            all_values, b_values = (history["scores"][scope] for scope in SCOPES)
            d_all = F(all_values[treatment]["next_completed"]) - F(all_values[comparison]["next_completed"])
            d_b = F(b_values[treatment]["next_completed"]) - F(b_values[comparison]["next_completed"])
            if (d_all < 0 < d_b if label == "audit_minus_D2" else d_b < 0 < d_all):
                good_histories.append(key)
        found = summary["opposing_directions"][label]
        successes = sum(counts[key] for key in good_histories)
        require(found["count"] == successes and found["denominator"] == totals[0]
                and found["distinct_count"] == len(good_histories) and found["distinct_denominator"] == len(weights),
                "Exact opposite-direction count differs")
        if totals[0]:
            lo, hi = found["interval"]
            n = totals[0]
            critical = NormalDist().inv_cdf(1 - settings["frequency_alpha"] / 2)
            require(0 <= lo <= successes / n <= hi <= 1, "Invalid Wilson bracket")
            for bound in (lo, hi):
                close_num((successes - n * bound) ** 2, critical ** 2 * n * bound * (1 - bound))
        else:
            require(found["interval"] is None, "Wilson interval without an eligible history")
    trigger = fsum(n * float(F(item["trigger_probability"]["overall"])) for _, n, _, item in weights)
    joint = fsum(n * float(F(item["p_B"]) * F(item["trigger_probability"].get("B", 0))) for _, n, _, item in weights)
    for name, expected in (("weighted_mass", trigger), ("B_and_trigger_mass", joint),
                           ("overall_probability", trigger / totals[0] if totals[0] else None),
                           ("B_probability", joint / totals[1] if totals[1] else None),
                           ("p_B_given_trigger", joint / trigger if trigger else None)):
        close_num(expected, summary["trigger"][name])
    overall, drift = (summary["next_completion"]["audit_minus_D2"][scope]["interval"] for scope in SCOPES)
    premise = summary["bootstrap_invalid"] == 0 and overall is not None and drift is not None
    supported = premise and overall[0] < overall[1] < 0 < drift[0] < drift[1]
    require(bool(supported) == summary["supports_average_tradeoff"], "Average-direction decision differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("analyze", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze", required=True)
    args = parser.parse_args()
    freeze, config = freeze_inputs(args.freeze)
    receipt, worlds, histories = load(args.out, freeze)
    require(len(worlds) == config["worlds"], "Incomplete fixed cohort")
    summary_file = args.out / "summary.json"
    if args.mode == "analyze":
        require(not summary_file.exists(), "Summary already sealed")
        summary = analyze(worlds, histories, config["statistics"])
        write_json(summary_file, {**summary, "provenance": receipt["provenance"]}, pretty=True)
        print(f'{summary["eligible"]} eligible worlds and {summary["distinct_histories"]} distinct histories.')
        return
    output = args.out / "independent.json"
    require(not output.exists(), "Independent verification already recorded")
    summary = read_json(summary_file)
    require(summary["provenance"] == receipt["provenance"], "Summary uses different inputs")
    study, checked = Study(config), set()
    for row, key in zip(worlds, roster(config), strict=True):
        result = verify_prefix(study, row, key)
        if result is not None and row["history"] not in checked:
            verify_history(study, result[0], result[1], histories[row["history"]])
            checked.add(row["history"])
        if (row["index"] + 1) % 200 == 0:
            print(f'Independent paths and accounts: {row["index"] + 1}/{len(worlds)} worlds', flush=True)
    require(checked == histories.keys(), "An eligible history escaped independent scoring")
    verify_summary(config, worlds, histories, summary)
    write_json(output, {"freeze": freeze, "summary_sha256": file_sha(summary_file), "worlds": len(worlds),
                        "histories_rescored": len(checked), "independent_tree_scores": "exact",
                        "exact_sign_counts": "verified", "paired_intervals": "verified",
                        "world_flow_and_accounting": "verified", "status": "verified"}, pretty=True)
    print("Independent tree scores, ledger totals, world bootstrap and Wilson intervals verified.")


if __name__ == "__main__":
    main()
