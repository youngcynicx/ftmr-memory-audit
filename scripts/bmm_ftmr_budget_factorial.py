"""Audit the sealed cohort and solve the four predeclared W2 budget cells."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction as F
from math import fsum
from pathlib import Path

import numpy as np

import bmm_ftmr_natural as natural
import bmm_ftmr_natural_stats as natural_stats
import bmm_g5a_plan
import bmm_w2_risk as w2
import bmm_w2_risk_stats as old
from bmm_g3_protocol import ROOT, file_sha, git, one_writer, read_json, write_json
from bmm_g5a_model import METRICS, Contract, Frame, bridge
from bmm_g5a_plan import Planner
from bmm_g5a_score import ReferenceScorer
from bmm_g5b_audit import hierarchy_at_root, pack, prefix_contribution, require, splice_audit
from bmm_v4_model import STATES


DIR = ROOT / "submission/ieee_access/ablation"
DESIGN = DIR / "design.json"
ARCHIVED = DIR / "archived-audit.json"
FROZEN = (DESIGN, ARCHIVED, DIR / "EXPERIMENT_PLAN.md", Path(__file__).resolve())
RECEIPTS = ("FTMR-W2-RISK", "FTMR-NATURAL-A", "FTMR-TOOL-API-B", "FTMR-PAPER-VALIDATION")
SCOPES = ("overall", "B")
ARMS = ("D0", "D2", "audit")
CELLS = ("natural", "A", "B", "fixed_5_10")
PAIRS = {"natural_q1": ("B", "natural"), "fixed_10_cap_5": ("fixed_5_10", "A")}


def inputs():
    design = read_json(DESIGN)
    git("merge-base", "--is-ancestor", design["manuscript_parent"], "HEAD")
    natural.freeze_inputs(design["natural_freeze"])
    config, worlds, fixed, cases = natural.inputs()
    old_receipts, hashes = {}, {}
    for name in RECEIPTS:
        receipt = read_json(ROOT / f"context/evidence/{name}.json")
        old_receipts[name] = receipt["git_commit"]
        for path, digest in receipt["artifacts"].items():
            require(file_sha(ROOT / path) == digest, f"Sealed evidence changed: {path}")
            hashes[path] = digest
    observed = {row["id"]: row for row in old.read_lines(natural.DIR / "a-results/natural-trees.jsonl.gz")}
    multiplicity = Counter(row["history"] for row in worlds if row["history"] is not None)
    require(list(item["name"] for item in design["cells"]) == list(CELLS)
            and fixed.keys() == observed.keys() == cases.keys() == multiplicity.keys(), "Cohort or design mismatch")
    require(len(worlds) == design["worlds"] and sum(multiplicity.values()) == design["eligible"]
            and len(cases) == design["unique_histories"]
            and sum(row["actual_B"] is True for row in worlds) == design["actual_initial_B"],
            "Reference membership changed")
    require(design["next_tasks_actual"] == natural.NEXT_TASKS, "Natural schedule task count differs")
    for identity, count in multiplicity.items():
        require(count == fixed[identity]["world_occurrences"] == observed[identity]["world_occurrences"]
                and F(fixed[identity]["p_B"]) == F(observed[identity]["p_B"]), "Archived multiplicity or B weight differs")
    return design, config, worlds, fixed, observed, cases, multiplicity, {"commits": old_receipts, "sha256": hashes}


def check_freeze(ref):
    freeze = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    git("merge-base", "--is-ancestor", freeze, "HEAD")
    for path in FROZEN:
        require(git("show", f"{freeze}:{path.relative_to(ROOT).as_posix()}") == path.read_bytes().replace(b"\r\n", b"\n"),
                f"Freeze mismatch: {path}")
    return freeze


def score_weights(study, events, root):
    posterior = old.audit_posterior(study, events)
    members = tuple(w2.is_b(state, root) for state in STATES)
    p_b = sum(p for p, take in zip(posterior, members, strict=True) if take)
    weights = {"overall": posterior}
    if p_b:
        weights["B"] = tuple(p / p_b if take else F(0) for p, take in zip(posterior, members, strict=True))
    return p_b, weights


def trigger_account(histories, counts):
    reaches = {"overall": [], "B": []}
    changes = {"overall": [], "B": []}
    n = sum(counts.values())
    mass_b = fsum(count * float(F(histories[k]["p_B"])) for k, count in counts.items())
    for identity, count in counts.items():
        case = histories[identity]
        for scope in case["scores"]:
            weight = count * (1 if scope == "overall" else float(F(case["p_B"])))
            parts = case["trigger_prefixes"]
            reached = sum(F(row[scope]["arrival"]) for row in parts)
            gain = sum(F(row[scope]["arrival"]) * F(row[scope]["conditional_difference"]) for row in parts)
            require(reached == F(case["trigger_probability"][scope]) and gain == old.change(case, scope, "audit", "D2"),
                    "Exact trigger-path sum differs from full-tree contrast")
            reaches[scope].append(weight * float(reached))
            changes[scope].append(weight * float(gain))
    reach, joint = (fsum(reaches[scope]) for scope in SCOPES)
    delta, delta_b = (fsum(changes[scope]) for scope in SCOPES)
    p_trigger, p_joint = reach / n, joint / n
    d_b = delta_b / joint if joint else None
    d_other = (delta - delta_b) / (reach - joint) if reach > joint else None
    contribution_b = delta_b / n
    contribution_other = (delta - delta_b) / n
    old.close_num(contribution_b + contribution_other, delta / n)
    return {
        "P_T": p_trigger, "P_B_and_T": p_joint, "P_T_given_B": joint / mass_b,
        "P_B_given_T": joint / reach if reach else None, "B_weight_sum": mass_b,
        "completion_delta_given_B_and_T": d_b, "completion_delta_given_nonB_and_T": d_other,
        "B_contribution_to_overall": contribution_b, "nonB_contribution_to_overall": contribution_other,
        "completion_delta_overall": delta / n, "completion_delta_B": delta_b / mass_b,
    }


def audit_archive():
    design, config, worlds, fixed, observed, cases, counts, binding = inputs()
    study = w2.Study(config)
    for identity, (prefix, root, _) in cases.items():
        p_b, _ = score_weights(study, w2.prefix_events(prefix), root)
        require(p_b == F(fixed[identity]["p_B"]), "Archive does not use the W2 scoring posterior")
        trees = observed[identity]["trees"]
        require(trees["D0"] == trees["D2"] == trees["audit"], "Archive fails natural tree identity")
        for rec in (fixed[identity], observed[identity]):
            for arms in rec["scores"].values():
                for score in arms.values():
                    total = F(score["current_completed"]) + F(score["next_completed"])
                    false = F(score["current_false_revision"]) + F(score["next_false_revision"])
                    require(total - false / 3 == F(score["utility"]), "Archived utility differs")
    archive = trigger_account(fixed, counts)
    summary = read_json(natural.ARCHIVE / "summary.json")
    old.close_num(archive["P_T"], summary["trigger"]["overall_probability"])
    old.close_num(archive["P_B_given_T"], summary["trigger"]["p_B_given_trigger"])
    for scope in SCOPES:
        old.close_num(archive[f"completion_delta_{scope}"], summary["next_completion"]["audit_minus_D2"][scope]["estimate"])
    live = read_json(natural.DIR / "b-results/summary.json")
    require(live["scenes"] == 32 and live["public_histories"] == 3
            and live["groups"]["all"]["common_choices"]["retry"] == 10
            and live["groups"]["B"]["common_choices"]["retry"] == 1 and live["meter"]["requests"] == 107,
            "Existing API evidence differs")
    return {"status": "verified", "source": design["manuscript_parent"], "inputs": binding,
            "cohort": {"worlds": len(worlds), "eligible": sum(counts.values()), "histories": len(cases),
                       "actual_B": design["actual_initial_B"], "scoring_B_mass": archive["B_weight_sum"]},
            "natural_identical_trees": len(observed), "fixed_trigger": archive, "model_requests": 0}


def engines(study, item, d2, matrices):
    follows_natural = item["remainder"] == "natural_q1"
    contract_type = natural.NaturalContract if follows_natural else Contract
    reference_type = natural.NaturalReference if follows_natural else ReferenceScorer
    signal = study.d2 if d2 else None
    args = study.cfg.emissions, signal, ("N", "E"), 5
    return contract_type(*args), reference_type(*args, matrices)


def root_for(item, fixed, observed):
    frame = observed if item["remainder"] == "natural_q1" else fixed
    return replace(frame, local=5 if item["local"] == "five" else observed.local)


def solve(study, item, root, joint, matrices, weights):
    pair = bridge(joint, matrices)
    trees, scoring = {}, {}
    for arm in ("D0", "D2"):
        contract, subjective = engines(study, item, arm == "D2", matrices)
        planner = Planner(contract, pair)
        choice = planner.solve(root)
        tree = choice.continuations[choice.chosen]
        require(subjective.read_tree(root, joint, tree) == choice.values[choice.chosen], "Subjective value mismatch")
        trees[arm] = tree
        scoring[arm] = engines(study, item, arm == "D2", (study.matrix,))[1]
    trees["audit"] = splice_audit(planner, root, trees["D2"])
    edits = w2.independent_splice(subjective, root, joint, trees["D2"], trees["audit"])
    scoring["audit"] = scoring["D2"]
    scores = {scope: {arm: natural.normalized_score(scoring[arm], root, weight, trees[arm])[0] for arm in ARMS}
              for scope, weight in weights.items()}
    parts = [{"steps": trace, "frame": asdict(edit[0]),
              **{scope: prefix_contribution(scoring["D2"], root, (weight,), trace, edit) for scope, weight in weights.items()}}
             for trace, edit in edits.items()]
    probabilities = {scope: F(sum(part[scope]["arrival"] for part in parts)) for scope in weights}
    return pack({"public_frame": asdict(root), "trees": trees, "scores": scores,
                 "trigger_prefixes": parts, "trigger_probability": probabilities})


def execute(output, freeze, study, design, worlds, fixed, observed, cases):
    base_table = bmm_g5a_plan.POWERS
    g = max(frames[2].global_left for frames in cases.values())
    bmm_g5a_plan.POWERS = base_table + tuple(100 ** i for i in range(len(base_table), g + 1))
    checkpoint = output / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    results = []
    for number, (identity, (prefix, fixed_frame, observed_frame)) in enumerate(cases.items(), 1):
        here = checkpoint / f"{identity}.json"
        if here.exists():
            row = read_json(here)
            require(row["freeze"] == freeze and row["id"] == identity, "Incompatible factorial checkpoint")
        else:
            events = w2.prefix_events(prefix)
            p_b, weights = score_weights(study, events, observed_frame)
            require(p_b == F(fixed[identity]["p_B"]), "Factorial B posterior changed")
            joint, matrices = hierarchy_at_root(study.cfg, events, 4)
            cells = {item["name"]: solve(study, item, root_for(item, fixed_frame, observed_frame), joint, matrices, weights)
                     for item in design["cells"]}
            for cell, sealed in (("natural", observed[identity]), ("fixed_5_10", fixed[identity])):
                require(all(value == sealed[key] for key, value in cells[cell].items()),
                        f"Archived {cell} regression differs at {identity}")
            row = {"freeze": freeze, "id": identity, "world_occurrences": fixed[identity]["world_occurrences"],
                   "p_B": fixed[identity]["p_B"], "cells": cells}
            write_json(here, row)
        results.append(row)
        if number % 12 == 0:
            print(f"Replanned all four cells for {number}/{len(cases)} histories", flush=True)
    w2.write_lines(output / "history-ledger.jsonl.gz", results)
    w2.write_lines(output / "world-join.jsonl.gz", ({k: world[k] for k in ("index", "history", "status", "natural", "actual_B")}
                                                    for world in worlds))
    files = {name: file_sha(output / name) for name in ("history-ledger.jsonl.gz", "world-join.jsonl.gz")}
    write_json(output / "capture.json", {"freeze": freeze, "histories": len(results), "files": files,
                                        "new_worlds": 0, "model_requests": 0}, pretty=True)


def cell_views(ledger, cell):
    return {k: {"p_B": row["p_B"], **row["cells"][cell]} for k, row in ledger.items()}


def analysis(design, worlds, ledger, counts, *, grouped):
    index = {name: i for i, name in enumerate((None, *ledger))}
    members = np.array([index[w["history"]] for w in worlds])
    denominator = np.zeros((len(index), 2))
    numerator = np.zeros((len(index), 4, 2))
    output = {}
    for j, cell in enumerate(CELLS):
        view = cell_views(ledger, cell)
        for identity, row in view.items():
            i = index[identity]
            denominator[i] = (1, float(F(row["p_B"])))
            for k, scope in enumerate(SCOPES):
                if denominator[i, k]:
                    numerator[i, j, k] = denominator[i, k] * float(old.change(row, scope, "audit", "D2"))
        means = old.mean_scores([view[row["history"]] for row in worlds if row["history"] is not None])
        trigger = trigger_account(view, counts)
        for scope in SCOPES:
            old.close_num(trigger[f"completion_delta_{scope}"], means[scope]["audit"]["next_completed"] - means[scope]["D2"]["next_completed"])
        contrasts = {label: {scope: {metric: arms[first][metric] - arms[second][metric] for metric in arms[first]}
                             for scope, arms in means.items()} for label, first, second in old.CONTRASTS}
        output[cell] = {"arm_means": means, "contrasts": contrasts, "trigger": trigger,
                        "identical_three_arm_trees": sum(row["trees"]["D0"] == row["trees"]["D2"] == row["trees"]["audit"]
                                                        for row in view.values()),
                        "D2_probe_positive_histories": sum(F(row["scores"]["overall"]["D2"]["reference_probe_used"]) > 0
                                                           for row in view.values()),
                        "override_positive_histories": sum(F(row["trigger_probability"]["overall"]) > 0 for row in view.values())}
    dw, nw = denominator[members], numerator[members]
    estimates = nw.sum(axis=0) / dw.sum(axis=0)
    draws = []
    for rows in old.batches(len(worlds), design):
        if grouped:
            weights = np.zeros((len(rows), len(index)), dtype=np.int64)
            np.add.at(weights, (np.arange(len(rows))[:, None], members[rows]), 1)
            den = weights @ denominator
            num = (weights @ numerator.reshape(len(index), -1)).reshape(len(rows), 4, 2)
        else:
            den = dw[rows].sum(axis=1)
            num = nw[rows].sum(axis=1)
        valid = (den > 0).all(axis=1)
        draws.append(num[valid] / den[valid, None, :])
    simulations = np.concatenate(draws)
    old_means = read_json(natural.DIR / "a-results/summary.json")["completion"]
    for j, cell in enumerate(CELLS):
        effects = {}
        for k, scope in enumerate(SCOPES):
            if cell in ("natural", "fixed_5_10"):
                old_result = old_means[cell]["audit_minus_D2"][scope]
                old.close_num(estimates[j, k], old_result["estimate"])
                effects[scope] = old_result
            else:
                effects[scope] = {"estimate": float(estimates[j, k]),
                                  "interval": np.quantile(simulations[:, j, k], (0.025, 0.975)).tolist()}
        output[cell]["audit_completion"] = effects
    primary = {}
    alpha = design["primary_family_alpha"] / (2 * design["primary_family_size"])
    for remainder, (hi, lo) in PAIRS.items():
        high, low = CELLS.index(hi), CELLS.index(lo)
        diff = simulations[:, high] - simulations[:, low]
        primary[remainder] = {scope: {"estimate": float(estimates[high, k] - estimates[low, k]),
                                     "interval": np.quantile(diff[:, k], (alpha, 1 - alpha)).tolist()}
                              for k, scope in enumerate(SCOPES)}
    interaction = {scope: primary["fixed_10_cap_5"][scope]["estimate"] - primary["natural_q1"][scope]["estimate"]
                   for scope in SCOPES}
    return {"cells": output, "primary_local_change": primary, "descriptive_interaction": interaction,
            "bootstrap_valid": len(simulations), "bootstrap_invalid": design["bootstrap_replicates"] - len(simulations)}


def verify(study, design, ledger, cases, fixed, observed, freeze):
    for identity, (prefix, fixed_frame, observed_frame) in cases.items():
        row = ledger[identity]
        p_b, weights = score_weights(study, w2.prefix_events(prefix), observed_frame)
        require(row["freeze"] == freeze and p_b == F(row["p_B"]) == F(fixed[identity]["p_B"]), "B membership drift")
        for item in design["cells"]:
            cell = item["name"]
            block = row["cells"][cell]
            root = root_for(item, fixed_frame, observed_frame)
            require(root == Frame(**block["public_frame"]), "Wrong public root")
            if cell in ("natural", "fixed_5_10"):
                sealed = observed[identity] if cell == "natural" else fixed[identity]
                require(all(value == sealed[key] for key, value in block.items()), "Original tree or score differs")
            for arm in ARMS:
                contract, reference = engines(study, item, arm != "D0", (study.matrix,))
                for scope, weight in weights.items():
                    tree = block["trees"][arm]
                    if isinstance(contract, natural.NaturalContract):
                        actual, _ = natural_stats.path_score(study, contract, root, weight, tree)
                    else:
                        actual = old.path_scores(study, root, contract, reference, weight, tree)
                    require(all(F(value) == actual[key] for key, value in block["scores"][scope][arm].items()),
                            f"Independent score differs: {identity}/{cell}/{arm}/{scope}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "execute", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze")
    args = parser.parse_args()
    if args.mode == "audit":
        write_json(args.out, audit_archive(), pretty=True)
        print("Archived cohort, W2 scoring probabilities, utilities and trigger decomposition verified.")
        return
    freeze = check_freeze(args.freeze)
    design, config, worlds, fixed, observed, cases, counts, binding = inputs()
    require(binding == read_json(ARCHIVED)["inputs"], "Audited inputs differ")
    study = w2.Study(config)
    output = args.out
    with one_writer(output):
        if args.mode == "execute":
            require(not (output / "capture.json").exists(), "The four-cell capture already exists")
            execute(output, freeze, study, design, worlds, fixed, observed, cases)
        capture = read_json(output / "capture.json")
        require(capture["freeze"] == freeze and all(file_sha(output / k) == v for k, v in capture["files"].items()),
                "Archived output differs")
        ledger = {row["id"]: row for row in old.read_lines(output / "history-ledger.jsonl.gz")}
        joined = old.read_lines(output / "world-join.jsonl.gz")
        require(ledger.keys() == cases.keys() and len(joined) == len(worlds)
                and all(all(oldrow[key] == value for key, value in newrow.items())
                        for oldrow, newrow in zip(worlds, joined, strict=True)), "Frozen world join differs")
        result = {"freeze": freeze, "worlds": len(worlds), "eligible": sum(counts.values()), "histories": len(ledger),
                  "actual_B": design["actual_initial_B"], "new_worlds": 0, "model_requests": 0,
                  **analysis(design, joined, ledger, counts, grouped=args.mode == "verify")}
        if args.mode == "execute":
            write_json(output / "summary.json", result, pretty=True)
        else:
            verify(study, design, ledger, cases, fixed, observed, freeze)
            natural_stats.compare(result, read_json(output / "summary.json"))
            write_json(output / "independent.json", {"status": "verified", "freeze": freeze, "paired_worlds": len(worlds),
                       "histories": len(ledger), "exact_trees": 4 * 3 * len(ledger), "model_requests": 0,
                       "paired_bootstrap": "verified", "summary_sha256": file_sha(output / "summary.json")}, pretty=True)
            print("Four-cell exact path scores and paired bootstrap independently verified.")


if __name__ == "__main__":
    main()
