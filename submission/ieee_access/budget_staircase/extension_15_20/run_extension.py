"""Solve and independently verify the frozen W2 local/global budget extension."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import fsum
from pathlib import Path
import sys

import numpy as np

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parents[3] / "scripts"))

import bmm_ftmr_budget_factorial as factorial
import bmm_ftmr_budget_staircase as base
import bmm_ftmr_budget_staircase_stats as stats
import bmm_ftmr_natural_stats as natural_stats
import bmm_w2_risk as w2
import bmm_w2_risk_stats as old
from bmm_ftmr_budget_staircase_forward import verify_history
from bmm_g3_protocol import ROOT, file_sha, git, one_writer, read_json, write_json
from bmm_g5b_audit import pack, require


FROZEN = tuple((DIR / name).relative_to(ROOT).as_posix() for name in ("EXPERIMENT_PLAN.md", "design.json", "run_extension.py"))
OLD_RESULTS = base.DIR / "results"
OLD_RECEIPT = ROOT / "context/evidence/FTMR-W2-BUDGET-STAIRCASE.json"


def configurations(design):
    return {base.cell_name(schedule, local): (schedule, min(local, funds) if funds is not None else local)
            for (schedule, funds), local in product(design["schedules"].items(), design["locals"])}


def initial_inputs(ref):
    frozen = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    git("merge-base", "--is-ancestor", frozen, "HEAD")
    for path in FROZEN:
        require(git("show", f"{frozen}:{path}") == (ROOT / path).read_bytes().replace(b"\r\n", b"\n"),
                f"Extension freeze differs: {path}")
    design = read_json(DIR / "design.json")
    git("merge-base", "--is-ancestor", design["staircase_close"], frozen)
    prior, config, study, joined, cases, counts, _, binding = base.load_inputs()
    base.check_freeze(design["staircase_freeze"], binding)
    receipt = read_json(OLD_RECEIPT)
    require(receipt["git_commit"] == design["staircase_evidence"] and receipt["verdict"] == "ACCEPT",
            "Unbound staircase evidence")
    prior_path = OLD_RESULTS.relative_to(ROOT).as_posix()
    require(not git("diff", "--name-only", design["staircase_evidence"], "--", prior_path), "Archived staircase altered")
    for filename, digest in receipt["artifacts"].items():
        require(file_sha(ROOT / filename) == digest, f"Prior artifact digest differs: {filename}")
    _, archive = stats.open_ledger(OLD_RESULTS, design["staircase_freeze"])
    require(list(archive) == list(cases) and old.read_lines(OLD_RESULTS / "world-join.jsonl.gz") == joined,
            "Staircase world join or history order differs")
    require(design["natural_global_range"] == prior["recorded_global_range"]
            and design["fixed_task5_cap"] == 5 and design["locals"] == [15, 20]
            and design["model_requests"] == design["new_worlds"] == 0, "Unexpected extension design")
    expected = {"natural_q1": None, "fixed_10_cap_5": 10, "fixed_15_cap_5": 15, "fixed_20_cap_5": 20}
    require(design["schedules"] == expected and len(set(configurations(design).values())) == 6,
            "Unexpected continuation schedule or effective grid")
    return frozen, design, prior, config, study, joined, cases, counts, archive


def case_for(case, funds):
    prefix, fixed, natural = case
    return prefix, (fixed if funds is None else replace(fixed, global_left=funds)), natural


def solve_job(job):
    output, freeze, h, case, schedules, unique = job
    cells = {}
    for schedule, funds in schedules.items():
        grid = [(name, local) for name, local in unique if name == schedule]
        _, block = base.solve_history((output, freeze, h, case_for(case, funds), grid))
        cells.update(block)
    return h, cells


def capture(output, freeze, design, config, workers, joined, cases, counts, archive):
    require(not (output / "capture.json").exists(), "Final ledger already captured")
    unique = sorted(set(configurations(design).values()))
    jobs = [(output, freeze, h, case, design["schedules"], unique) for h, case in cases.items()]
    ledger = []
    with ProcessPoolExecutor(max_workers=workers, initializer=base.init_worker,
                             initargs=(config, design["natural_global_range"][1])) as executor:
        for i, (h, cells) in enumerate(executor.map(solve_job, jobs), 1):
            require({F(record["p_B"]) for record in cells.values()} == {F(archive[h]["p_B"])}
                    and len(cells) == len(unique), "Incomplete grid or B score changed")
            ledger.append({"id": h, "p_B": archive[h]["p_B"], "world_occurrences": counts[h],
                           "observed_local": cases[h][2].local,
                           "cells": {cell: record["data"] for cell, record in cells.items()}})
            if i % 6 == 0:
                print(f"Solved {i}/{len(cases)} histories", flush=True)
    w2.write_lines(output / "history-ledger.jsonl.gz", ledger)
    w2.write_lines(output / "world-join.jsonl.gz", joined)
    receipted = {name: file_sha(output / name) for name in ("history-ledger.jsonl.gz", "world-join.jsonl.gz")}
    write_json(output / "capture.json", {"freeze": freeze, "histories": len(ledger),
                                        "effective_cells": len(unique), "nominal_cells": len(configurations(design)),
                                        "files": receipted, "new_worlds": 0, "model_requests": 0}, pretty=True)


def weighted_metrics(views, counts, scope, field):
    rows = [(counts[h] * (1 if scope == "overall" else F(view["p_B"])), field(view))
            for h, view in views.items() if scope == "overall" or F(view["p_B"])]
    denom = fsum(weight for weight, _ in rows)
    columns = sorted({key for _, row in rows for key in row})
    return {key: fsum(float(weight * F(row.get(key, 0))) for weight, row in rows) / denom for key in columns}


def analyze(design, prior, freeze, joined, ledger, counts, archive, *, grouped):
    mapping = {nominal: base.cell_name(*effective) for nominal, effective in configurations(design).items()}
    reference = [base.cell_name(schedule, design["reference_local"]) for schedule in prior["remainders"]]
    cells = list(dict.fromkeys((*mapping.values(), *reference)))
    extended = {h: {**row, "cells": row["cells"] | {cell: archive[h]["cells"][cell] for cell in reference}}
                for h, row in ledger.items()}
    require(all(row["cells"].keys() == set(cells) for row in extended.values()), "Unexpected effective ledger cells")
    point, draws, bootstrap = stats.bootstrap(prior, joined, extended, cells, grouped=grouped)
    occurrences = [row["history"] for row in joined if row["history"] is not None]
    views = {key: factorial.cell_views(extended, key) for key in cells}
    effective = {}
    for j, key in enumerate(cells):
        view = views[key]
        results = stats.cell_summary(view, counts, occurrences)
        results["descriptive_estimates"] = {
            name: {"estimate": float(point[j, q]),
                   "marginal_95_percentile_interval": np.quantile(draws[:, j, q], (0.025, 0.975), method="linear").tolist()}
            for q, name in enumerate(stats.ENDPOINTS)}
        results["next_local_release"] = {
            scope: {arm: weighted_metrics(view, counts, scope, lambda row: row["next_local_release"][scope][arm])
                    for arm in base.ARMS} for scope in stats.SCOPES}
        effective[key] = results

    def difference(high, low, tail=None):
        high, low = mapping.get(high, high), mapping.get(low, low)
        by_endpoint = {}
        for q, name in enumerate(stats.ENDPOINTS):
            histories = [h for h in ledger if q != 2 or F(ledger[h]["p_B"])]
            values = [stats.endpoints(views[high][h])[q] - stats.endpoints(views[low][h])[q] for h in histories]
            weights = [counts[h] * (F(ledger[h]["p_B"]) if q == 2 else 1) for h in histories]
            result = stats.value_signs(values, weights)
            hi, lo = cells.index(high), cells.index(low)
            old.close_num(result["mean"], point[hi, q] - point[lo, q])
            if tail is not None:
                result["bonferroni_interval"] = np.quantile(draws[:, hi, q] - draws[:, lo, q],
                                                             (tail, 1 - tail), method="linear").tolist()
            by_endpoint[name] = result
        return by_endpoint

    pairs = design["primary_pairs_high_minus_low"]
    require(len(pairs) * len(stats.ENDPOINTS) == design["primary_family_size"], "Inference family size differs")
    tail = prior["primary_family_alpha"] / (2 * design["primary_family_size"])
    primary = {name: difference(*pair, tail=tail) for name, pair in pairs.items()}
    other_pairs = {f"{name}_L20_minus_L15": (base.cell_name(name, 20), base.cell_name(name, 15))
                   for name in design["schedules"] if name != "natural_q1"}
    other_pairs["fixed_G20_minus_G15_at_nominal_L20"] = ("fixed_20_cap_5_L20", "fixed_15_cap_5_L20")
    for key in reference:
        schedule, _ = key.rsplit("_L", 1)
        for local in design["locals"]:
            nominal = base.cell_name(schedule, local)
            other_pairs[f"{nominal}_minus_L7"] = (nominal, key)
    return {"freeze": freeze, "nominal_to_effective": mapping, "primary": primary,
            "bootstrap": bootstrap, "primary_quantiles": [tail, 1 - tail],
            "effective_cells_including_L7_reference": effective,
            "descriptive_contrasts": {name: difference(*pair) for name, pair in other_pairs.items()}}


def open_capture(output, freeze, joined, cases):
    frame, ledger = stats.open_ledger(output, freeze)
    require(ledger.keys() == cases.keys() and old.read_lines(output / "world-join.jsonl.gz") == joined,
            "Wrong roster or history ledger")
    return frame, ledger


def verify(output, freeze, design, prior, study, joined, cases, counts, archive):
    frame, ledger = open_capture(output, freeze, joined, cases)
    diagnostic = {}
    unique = sorted(set(configurations(design).values()))
    for i, (h, row) in enumerate(ledger.items(), 1):
        require(counts[h] == row["world_occurrences"] and F(row["p_B"]) == F(archive[h]["p_B"]),
                "History multiplicity or B membership changed")
        gate = {}
        for schedule, funds in design["schedules"].items():
            effective = [local for name, local in unique if name == schedule]
            gate.update(verify_history(study, case_for(cases[h], funds), row,
                                       {"remainders": [schedule], "locals": effective}))
        diagnostic[h] = gate
        if i % 6 == 0:
            print(f"Independently replayed {i}/{len(ledger)} histories", flush=True)
    independent = analyze(design, prior, freeze, joined, ledger, counts, archive, grouped=True)
    natural_stats.compare(independent, read_json(output / "summary.json"))
    require(independent["bootstrap"] == read_json(OLD_RESULTS / "independent.json")["bootstrap"],
            "The inherited bootstrap indices or denominator validity changed")
    gates = {}
    for schedule, local in unique:
        cell = base.cell_name(schedule, local)
        view = factorial.cell_views(ledger, cell)
        tagged = {h: {**v, "gate": diagnostic[h][cell]} for h, v in view.items()}
        gates[cell] = {scope: weighted_metrics(tagged, counts, scope, lambda row: row["gate"][scope])
                       for scope in stats.SCOPES}
        trigger = independent["effective_cells_including_L7_reference"][cell]["trigger"]
        for scope, key in (("overall", "P_T"), ("B", "P_T_given_B")):
            old.close_num(gates[cell][scope]["replaceable_retry"], trigger[key])
    w2.write_lines(output / "path-gates.jsonl.gz", (pack({"id": h, "cells": row}) for h, row in diagnostic.items()))
    write_json(output / "path-gate-summary.json", gates, pretty=True)
    files = {name: file_sha(output / name) for name in (
        *frame["files"], "capture.json", "summary.json", "path-gates.jsonl.gz", "path-gate-summary.json")}
    write_json(output / "independent.json", {
        "status": "verified", "freeze": freeze, "worlds": len(joined), "eligible": sum(counts.values()),
        "histories": len(ledger), "nominal_cells": frame["nominal_cells"], "effective_cells": frame["effective_cells"],
        "policy_trees": frame["effective_cells"] * len(ledger) * len(base.ARMS),
        "model_requests": 0, "new_worlds": 0, "bootstrap": independent["bootstrap"], "files": files,
        "checks": ["same sealed archive and world join", "distinct root accounts and nominal clipping",
                   "exact independent scores, both accounts, releases, authorization, tree horizon",
                   "exact trigger and decomposition", "grouped bootstrap and family-adjusted intervals"]}, pretty=True)
    print("Independent trees, paths, and paired intervals verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("execute", "summarize", "verify"))
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    require(np.__version__ == "2.3.5" and args.workers > 0, "Use NumPy 2.3.5 and a positive worker count")
    freeze, design, prior, config, study, joined, cases, counts, archive = initial_inputs(args.freeze)
    with one_writer(args.out):
        if args.mode == "verify":
            verify(args.out, freeze, design, prior, study, joined, cases, counts, archive)
            return
        if args.mode == "execute":
            capture(args.out, freeze, design, config, args.workers, joined, cases, counts, archive)
        require(not (args.out / "summary.json").exists(), "Summary already exists")
        _, ledger = open_capture(args.out, freeze, joined, cases)
        write_json(args.out / "summary.json",
                   analyze(design, prior, freeze, joined, ledger, counts, archive, grouped=False), pretty=True)
        print("Frozen local/global extension analysis complete", flush=True)


if __name__ == "__main__":
    main()
