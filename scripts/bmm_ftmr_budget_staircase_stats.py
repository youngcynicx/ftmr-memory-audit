"""World-paired analyses and auditable receipts for the frozen staircase."""

from hashlib import sha256
from itertools import product
from fractions import Fraction as F
from math import fsum

import numpy as np

import bmm_ftmr_budget_factorial as factorial
import bmm_ftmr_natural_stats as natural_stats
import bmm_w2_risk as w2
import bmm_w2_risk_stats as old
from bmm_ftmr_budget_staircase import cell_name, verify_anchors
from bmm_ftmr_budget_staircase_forward import verify_history
from bmm_g3_protocol import file_sha, read_json, write_json
from bmm_g5b_audit import pack, require


SCOPES = ("overall", "B")
CONTRASTS = (("D2_minus_D0", "D2", "D0"), ("audit_minus_D2", "audit", "D2"))
ENDPOINTS = ("D2_purchase", "override_completion_overall", "override_completion_B")


def open_ledger(output, freeze):
    capture = read_json(output / "capture.json")
    require(capture["freeze"] == freeze and capture["new_worlds"] == capture["model_requests"] == 0
            and all(file_sha(output / name) == digest for name, digest in capture["files"].items()),
            "Capture receipt or artifact differs")
    data = old.read_lines(output / "history-ledger.jsonl.gz")
    ledger = {row["id"]: row for row in data}
    require(capture["histories"] == len(data) == len(ledger), "Capture duplicates or misses a history")
    return capture, ledger


def endpoints(view):
    return (F(view["scores"]["overall"]["D2"]["reference_probe_used"]),
            old.change(view, "overall", "audit", "D2"),
            old.change(view, "B", "audit", "D2") if F(view["p_B"]) else F(0))


def value_signs(values, weights):
    positive, negative = sum(value > 0 for value in values), sum(value < 0 for value in values)
    mean = fsum(float(value * weight) for value, weight in zip(values, weights, strict=True)) / fsum(weights)
    if abs(mean) < 1e-13 and sum(value * weight for value, weight in zip(values, weights, strict=True)) == 0:
        mean = 0.0
    return {"mean": mean, "positive_histories": positive, "negative_histories": negative,
            "zero_histories": len(values) - positive - negative,
            "exact_pointwise_zero": positive == negative == 0}


def bootstrap(design, joined, ledger, cells, *, grouped):
    history_names = list(ledger)
    histories = {name: j for j, name in enumerate((None, *history_names))}
    members = np.array([histories[world["history"]] for world in joined])
    weights = np.zeros((len(histories), 3))
    values = np.zeros((len(histories), len(cells), 3))
    for h, row in ledger.items():
        i = histories[h]
        weights[i] = (1, 1, float(F(row["p_B"])))
        for j, cell in enumerate(cells):
            metrics = endpoints({"p_B": row["p_B"], **row["cells"][cell]})
            values[i, j] = weights[i] * np.array(metrics, dtype=np.float64)
    world_weights, world_values = weights[members], values[members]
    point = world_values.sum(axis=0) / world_weights.sum(axis=0)
    draws = []
    index_digest = sha256()
    for indices in old.batches(len(joined), design):
        index_digest.update(indices.astype("<u2").tobytes())
        if grouped:
            count = np.stack([np.bincount(members[row], minlength=len(histories)) for row in indices])
            denom = count @ weights
            num = (count @ values.reshape(len(histories), -1)).reshape(-1, len(cells), 3)
        else:
            denom = world_weights[indices].sum(axis=1)
            num = world_values[indices].sum(axis=1)
        valid = (denom > 0).all(axis=1)
        draws.append(num[valid] / denom[valid, None, :])
    samples = np.concatenate(draws)
    return point, samples, {"valid": len(samples), "invalid": design["bootstrap_replicates"] - len(samples),
                             "indices_sha256_uint16_le": index_digest.hexdigest()}


def cell_summary(view, counts, occurrences):
    means = old.mean_scores([view[h] for h in occurrences])
    trigger = factorial.trigger_account(view, counts)
    for scope in SCOPES:
        arms = means[scope]
        old.close_num(trigger[f"completion_delta_{scope}"], arms["audit"]["next_completed"] - arms["D2"]["next_completed"])
    reach = trigger["P_T"]
    trigger["completion_delta_given_T"] = trigger["completion_delta_overall"] / reach if reach else None
    trigger["P_nonB_and_T"] = reach - trigger["P_B_and_T"]
    contrasts = {}
    for label, a, b in CONTRASTS:
        contrasts[label] = {}
        for scope in SCOPES:
            records = [(h, row) for h, row in view.items() if scope in row["scores"]]
            weights = [counts[h] * (1 if scope == "overall" else F(row["p_B"])) for h, row in records]
            contrasts[label][scope] = {}
            for metric in means[scope][a]:
                changes = [old.change(row, scope, a, b, metric=metric) for _, row in records]
                effect = value_signs(changes, weights)
                old.close_num(effect["mean"], means[scope][a][metric] - means[scope][b][metric])
                contrasts[label][scope][metric] = effect
    return {"arm_means": means, "contrasts": contrasts, "trigger": trigger,
            "trees_changed_histories": {label: sum(row["trees"][a] != row["trees"][b] for row in view.values())
                                        for label, a, b in CONTRASTS},
            "identical_three_arm_trees": sum(row["trees"]["D0"] == row["trees"]["D2"] == row["trees"]["audit"]
                                             for row in view.values()),
            "purchase_positive_histories": sum(F(row["scores"]["overall"]["D2"]["reference_probe_used"]) > 0
                                               for row in view.values()),
            "trigger_positive_histories": sum(F(row["trigger_probability"]["overall"]) > 0 for row in view.values())}


def analysis(design, joined, ledger, counts, *, grouped):
    require(design["primary_endpoints"] == list(ENDPOINTS) and design["primary_family_size"] == len(ENDPOINTS),
            "Primary definitions differ")
    grid = list(product(design["remainders"], design["locals"]))
    cells = [cell_name(*entry) for entry in grid]
    require(all(row["cells"].keys() == set(cells) for row in ledger.values()), "Incomplete budget staircase")
    point, samples, audit = bootstrap(design, joined, ledger, cells, grouped=grouped)
    occurrences = [row["history"] for row in joined if row["history"] is not None]
    by_cell = {}
    for j, (schedule, local) in enumerate(grid):
        key = cells[j]
        view = factorial.cell_views(ledger, key)
        summary = cell_summary(view, counts, occurrences)
        summary["remainder"], summary["local"] = schedule, local
        summary["descriptive_estimates"] = {
            name: {"estimate": float(point[j, q]),
                   "marginal_95_percentile_interval": np.quantile(samples[:, j, q], (0.025, 0.975), method="linear").tolist()}
            for q, name in enumerate(ENDPOINTS)}
        by_cell[key] = summary
        old.close_num(point[j, 0], summary["arm_means"]["overall"]["D2"]["reference_probe_used"])
        old.close_num(point[j, 1], summary["trigger"]["completion_delta_overall"])
        old.close_num(point[j, 2], summary["trigger"]["completion_delta_B"])

    def compare_cells(high, low):
        high_view = factorial.cell_views(ledger, high)
        low_view = factorial.cell_views(ledger, low)
        results = {}
        for q, metric in enumerate(ENDPOINTS):
            history = [h for h in ledger if q != 2 or F(ledger[h]["p_B"])]
            weights = [counts[h] * (F(ledger[h]["p_B"]) if q == 2 else 1) for h in history]
            values = [endpoints(high_view[h])[q] - endpoints(low_view[h])[q] for h in history]
            stats = value_signs(values, weights)
            old.close_num(stats["mean"], point[cells.index(high), q] - point[cells.index(low), q])
            results[metric] = stats
        return results

    remainder = design["primary_remainder"]
    high, low = (cell_name(remainder, design[key]) for key in ("primary_high", "primary_low"))
    tail = design["primary_family_alpha"] / (2 * design["primary_family_size"])
    changes = samples[:, cells.index(high)] - samples[:, cells.index(low)]
    primary = compare_cells(high, low)
    for q, name in enumerate(ENDPOINTS):
        primary[name]["bonferroni_interval"] = np.quantile(changes[:, q], (tail, 1 - tail), method="linear").tolist()
    adjacent = {
        schedule: {f"{hi}_minus_{lo}": compare_cells(cell_name(schedule, hi), cell_name(schedule, lo))
                   for lo, hi in zip(design["locals"], design["locals"][1:])}
        for schedule in design["remainders"]}
    a, b = design["remainders"]
    remainder_changes = {str(local): compare_cells(cell_name(b, local), cell_name(a, local)) for local in design["locals"]}
    return {"bootstrap": audit, "primary_quantiles": [tail, 1 - tail], "primary_natural_L7_minus_L5": primary,
            "cells": by_cell, "descriptive_adjacent_high_minus_low": adjacent,
            "descriptive_fixed_minus_natural_at_same_L": remainder_changes}


def summarize_capture(output, design, freeze, joined, counts):
    _, ledger = open_ledger(output, freeze)
    result = analysis(design, joined, ledger, counts, grouped=False)
    write_json(output / "summary.json", {"freeze": freeze, **result}, pretty=True)
    print("Frozen world-level analysis complete", flush=True)


def verify_capture(output, design, freeze, study, joined, cases, counts, anchors):
    capture, ledger = open_ledger(output, freeze)
    require(ledger.keys() == cases.keys() and old.read_lines(output / "world-join.jsonl.gz") == joined,
            "World roster or history coverage changed")
    known = {h: {cell: {"p_B": row["p_B"], "data": val} for cell, val in row["cells"].items()}
             for h, row in ledger.items()}
    verify_anchors(design, known, cases, anchors)
    diagnostics = {}
    for number, (h, row) in enumerate(ledger.items(), 1):
        require(counts[h] == row["world_occurrences"], "Ledger weight differs from world occurrences")
        diagnostics[h] = verify_history(study, cases[h], row, design)
        if number % 12 == 0:
            print(f"Independently scored all 30 trees for {number}/{len(ledger)} histories", flush=True)
    # Confirm the registered precision rule with an independent reduction of identical paired rows.
    result = analysis(design, joined, ledger, counts, grouped=True)
    natural_stats.compare({"freeze": freeze, **result}, read_json(output / "summary.json"))
    w2.write_lines(output / "path-gates.jsonl.gz", (pack({"id": h, "cells": d}) for h, d in diagnostics.items()))
    gate_means = {}
    for cell in result["cells"]:
        gate_means[cell] = {}
        for scope in SCOPES:
            weighted = [(counts[h] * (1 if scope == "overall" else F(ledger[h]["p_B"])), data[cell][scope])
                        for h, data in diagnostics.items() if scope in data[cell]]
            weight = fsum(w for w, _ in weighted)
            gate_means[cell][scope] = {key: fsum(float(w * score[key]) for w, score in weighted) / weight
                                       for key in weighted[0][1]}
            trigger = result["cells"][cell]["trigger"]
            label = "P_T" if scope == "overall" else "P_T_given_B"
            old.close_num(gate_means[cell][scope]["replaceable_retry"], trigger[label])
    write_json(output / "path-gate-summary.json", gate_means, pretty=True)
    files = {name: file_sha(output / name) for name in (
        *capture["files"], "capture.json", "summary.json", "path-gates.jsonl.gz", "path-gate-summary.json")}
    write_json(output / "independent.json", {
        "status": "verified", "freeze": freeze, "worlds": len(joined), "eligible": sum(counts.values()),
        "histories": len(ledger), "cells": capture["cells"], "policy_trees": capture["cells"] * len(ledger) * 3,
        "model_requests": 0, "new_worlds": 0, "bootstrap": result["bootstrap"], "files": files,
        "checks": ["four known cells regenerated exactly", "all ledger worlds and cutoff weights",
                   "independent forward scoring of all archived trees and both accounts",
                   "task-5 release, report expiry, legal write and tree horizon",
                   "exact override trigger set, arrival, conditional completion and utility",
                   "trigger decomposition and grouped world-paired bootstrap with frozen indices"]}, pretty=True)
    print("Independent forward scores, paths, and paired interval verification complete", flush=True)
