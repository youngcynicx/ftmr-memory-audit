"""Run the frozen W2 local-allowance staircase with exact per-cell policies."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

import bmm_ftmr_budget_factorial as anchor
import bmm_ftmr_natural as natural
import bmm_g5a_plan
import bmm_w2_risk as w2
import bmm_w2_risk_stats as old
from bmm_g3_protocol import ROOT, canonical, file_sha, git, one_writer, read_json, write_json
from bmm_g5a_model import bridge
from bmm_g5b_audit import hierarchy_at_root, pack, prefix_contribution, require


DIR = ROOT / "submission/ieee_access/budget_staircase"
DESIGN = DIR / "design.json"
INPUTS = DIR / "inputs.json"
AUTHOR = DIR / "author-snapshot.json"
ARCHIVE = anchor.DIR / "results"
BIND = (
    "scripts", "projects/bayesian-memory-maze/src", "projects/bayesian-memory-maze/g4",
    "projects/bayesian-memory-maze/g5-a", "projects/bayesian-memory-maze/g5-b",
    "projects/bayesian-memory-maze/paper", "submission/ieee_access/ablation",
    "tests/acceptance/ftmr_w2_risk.py", "context/evidence/FTMR-W2-RISK.json",
    "context/evidence/FTMR-NATURAL-A.json", "context/evidence/FTMR-TOOL-API-B.json",
    "context/evidence/FTMR-PAPER-VALIDATION.json",
    *(str((DIR / name).relative_to(ROOT).as_posix()) for name in (
        "EXPERIMENT_PLAN.md", "design.json", "author-snapshot.json", "inputs.json")),
)
JOIN_KEYS = ("index", "history", "status", "natural", "actual_B")
ARMS = anchor.ARMS


def load_inputs():
    design = read_json(DESIGN)
    old_design, config, worlds, fixed, observed, cases, counts, binding = anchor.inputs()
    require(binding == read_json(anchor.ARCHIVED)["inputs"], "Inherited archive binding mismatch")
    require(anchor.check_freeze(design["anchor_freeze"]) == design["anchor_freeze"],
            "Known factorial design freeze changed")
    git("merge-base", "--is-ancestor", design["anchor_result_commit"], design["base_commit"])
    git("merge-base", "--is-ancestor", design["base_commit"], "HEAD")
    archive_paths = ("capture.json", "history-ledger.jsonl.gz", "world-join.jsonl.gz", "summary.json", "independent.json")
    for name in archive_paths:
        path = ARCHIVE / name
        source = git("show", f"{design['anchor_result_commit']}:{path.relative_to(ROOT).as_posix()}")
        require(source == path.read_bytes(), f"Known factorial archive changed: {name}")
    old_rows = old.read_lines(ARCHIVE / "history-ledger.jsonl.gz")
    old_join = old.read_lines(ARCHIVE / "world-join.jsonl.gz")
    joined = [{key: row[key] for key in JOIN_KEYS} for row in worlds]
    require(old_join == joined and len(worlds) == design["worlds"]
            and [row["index"] for row in joined] == list(range(design["worlds"])),
            "World indices, cutoff, or old pairing changed")
    w2.roster(config)
    eligible = [row for row in joined if row["history"] is not None]
    balance = [row["natural"]["global"] for row in eligible]
    require(len(eligible) == design["eligible"] and len(cases) == design["unique_histories"]
            and sum(row["actual_B"] is True for row in eligible) == design["actual_initial_B"]
            and dict(Counter(str(row["natural"]["local"]) for row in eligible)) == design["recorded_local_counts"]
            and [min(balance), max(balance)] == design["recorded_global_range"], "Cutoff balances or counts changed")
    require(design["locals"] == [3, 4, 5, 6, 7] and design["arms"] == list(ARMS)
            and design["remainders"] == list(anchor.PAIRS)
            and design["next_tasks_actual"] == old_design["next_tasks_actual"] == natural.NEXT_TASKS,
            "Incompatible design")
    latest = {row["id"]: row for row in old_rows}
    require(latest.keys() == cases.keys() and len(old_rows) == len(latest), "Known anchor ledger binding mismatch")
    for h, row in latest.items():
        require(F(row["p_B"]) == F(fixed[h]["p_B"]) == F(observed[h]["p_B"])
                and row["world_occurrences"] == counts[h], "Known weights changed")
    study = w2.Study(config)
    sources = git("ls-files", "-z", "--", *BIND).decode().strip("\0").split("\0")
    paths = set(sources) | {AUTHOR.relative_to(ROOT).as_posix(), DESIGN.relative_to(ROOT).as_posix()}
    hashes = {}
    for path in sorted(paths):
        if ROOT / path == INPUTS:
            continue
        raw = (ROOT / path).read_bytes()
        if Path(path).suffix in {".py", ".md", ".json", ".csv", ".txt", ".tsv"}:
            raw = raw.replace(b"\r\n", b"\n")
        hashes[path] = sha256(raw).hexdigest()
    inputs = {"author_snapshot": read_json(AUTHOR), "base_commit": design["base_commit"],
              "archive_commit": design["anchor_result_commit"], "sealed_receipts": binding,
              "freeze_paths_sha256_text_lf": hashes}
    return design, config, study, joined, cases, counts, latest, inputs


def check_freeze(ref, inputs):
    frozen = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    git("merge-base", "--is-ancestor", frozen, "HEAD")
    require(not git("diff", "--name-only", frozen, "--", *BIND), "Frozen files differ from checkout")
    raw = git("show", f"{frozen}:{INPUTS.relative_to(ROOT).as_posix()}")
    require(raw == INPUTS.read_bytes().replace(b"\r\n", b"\n") and read_json(INPUTS) == inputs,
            "Current file hashes differ from the prospective manifest")
    return frozen


def cell_name(schedule, local):
    return f"{schedule}_L{local}"


def root_for(schedule, local, fixed, observed):
    return replace(observed if schedule == "natural_q1" else fixed, local=local)


def plan_public(cfg, signal, schedule, root, events):
    """Plan only from public inputs, without receiving W2 scores, rates, or labels."""
    joint, matrices = hierarchy_at_root(cfg, events, 4)
    pair = bridge(joint, matrices)
    natural_rule = schedule == "natural_q1"
    contract_type = natural.NaturalContract if natural_rule else w2.Contract
    reference_type = natural.NaturalReference if natural_rule else w2.ReferenceScorer
    trees = {}
    for arm, cue in (("D0", None), ("D2", signal)):
        args = cfg.emissions, cue, ("N", "E"), 5
        planner = bmm_g5a_plan.Planner(contract_type(*args), pair)
        reference = reference_type(*args, matrices)
        solution = planner.solve(root)
        tree = solution.continuations[solution.chosen]
        require(reference.read_tree(root, joint, tree) == solution.values[solution.chosen],
                "Policy value under the public belief failed exact replay")
        trees[arm] = tree
    trees["audit"] = w2.splice_audit(planner, root, trees["D2"])
    edits = w2.independent_splice(reference, root, joint, trees["D2"], trees["audit"])
    return trees, edits


def score_private(study, schedule, root, events, trees, edits):
    p_b, weights = anchor.score_weights(study, events, root)
    references = {arm: anchor.engines(study, {"remainder": schedule}, arm != "D0", (study.matrix,))[1]
                  for arm in ARMS}
    scores, releases = {}, {}
    for scope, weight in weights.items():
        evaluations = {arm: natural.normalized_score(references[arm], root, weight, trees[arm]) for arm in ARMS}
        scores[scope] = {arm: values[0] for arm, values in evaluations.items()}
        releases[scope] = {arm: {str(local): prob for local, prob in values[1].items()}
                           for arm, values in evaluations.items()}
    parts = [{"steps": trace, "frame": asdict(edit[0]),
              **{scope: prefix_contribution(references["D2"], root, (weight,), trace, edit)
                 for scope, weight in weights.items()}}
             for trace, edit in edits.items()]
    return p_b, pack({"public_frame": asdict(root), "trees": trees, "scores": scores,
                      "trigger_prefixes": parts, "trigger_probability": {
                          scope: F(sum(part[scope]["arrival"] for part in parts)) for scope in weights},
                      "next_local_release": releases})


def init_worker(config, max_balance):
    global worker_study
    worker_study = w2.Study(config)
    bmm_g5a_plan.POWERS = tuple(100 ** i for i in range(max_balance + 1))


def solve_history(job):
    output, freeze, h, (prefix, fixed, observed), grid = job
    events = w2.prefix_events(prefix)
    results = {}
    for schedule, local in grid:
        root = root_for(schedule, local, fixed, observed)
        cell = cell_name(schedule, local)
        checkpoint = output / "checkpoints" / f"{h}_{cell}.json.gz"
        if not checkpoint.exists():
            trees, edits = plan_public(worker_study.cfg, worker_study.d2, schedule, root, events)
            p_b, data = score_private(worker_study, schedule, root, events, trees, edits)
            record = {"id": h, "cell": cell, "p_B": str(p_b), "freeze": freeze, "data": data}
            write_json(checkpoint, {"record": record, "sha256": sha256(canonical(record)).hexdigest()})
        saved = read_json(checkpoint)
        record = saved["record"]
        require(saved["sha256"] == sha256(canonical(record)).hexdigest()
                and (record["id"], record["cell"], record["freeze"]) == (h, cell, freeze)
                and record["data"]["public_frame"] == asdict(root), f"Checkpoint mismatch: {checkpoint}")
        results[cell] = record
    return h, results


def run_grid(executor, output, freeze, cases, grids):
    jobs = [(output, freeze, h, case, grids[h]) for h, case in cases.items()]
    rows = {}
    for number, (h, blocks) in enumerate(executor.map(solve_history, jobs), 1):
        rows[h] = blocks
        if number % 12 == 0:
            print(f"Processed {number}/{len(jobs)} histories", flush=True)
    return rows


def verify_anchors(design, rows, cases, anchors):
    for h, cells in rows.items():
        observed = cases[h][2]
        for schedule in design["remainders"]:
            for cap, old_name in ((observed.local, anchor.PAIRS[schedule][1]), (5, anchor.PAIRS[schedule][0])):
                record = cells[cell_name(schedule, cap)]
                expected = anchors[h]["cells"][old_name]
                require(F(record["p_B"]) == F(anchors[h]["p_B"])
                        and all(record["data"][key] == value for key, value in expected.items()),
                        f"Exact archived factorial mismatch for {h}, {old_name}")


def execute(output, freeze, design, config, joined, cases, counts, anchors, workers, anchors_only):
    require(not (output / "capture.json").exists(), "Final capture already exists; use verify")
    kwargs = {"max_workers": workers, "initializer": init_worker,
              "initargs": (config, design["recorded_global_range"][1])}
    with ProcessPoolExecutor(**kwargs) as executor:
        anchor_grids = {h: list(product(design["remainders"], (case[2].local, 5))) for h, case in cases.items()}
        print("Re-solving the four known factorial cells", flush=True)
        known = run_grid(executor, output, freeze, cases, anchor_grids)
        verify_anchors(design, known, cases, anchors)
        write_json(output / "anchor-regression.json", {
            "status": "verified", "freeze": freeze, "source_commit": design["anchor_result_commit"],
            "source_ledger_sha256": file_sha(ARCHIVE / "history-ledger.jsonl.gz"),
            "exact_history_cells": 4 * len(cases), "exact_trees": 12 * len(cases),
            "eligible_occurrences": len([row for row in joined if row["history"] is not None]),
            "recorded_local_counts": design["recorded_local_counts"]}, pretty=True)
        print("All known factorial roots, trees, posterior weights, scores, and trigger traces match exactly", flush=True)
        if anchors_only:
            return
        full_grid = list(product(design["remainders"], design["locals"]))
        remaining = {h: [cell for cell in full_grid if cell not in old_grid]
                     for h, old_grid in anchor_grids.items()}
        print("Solving the rest of the frozen grid", flush=True)
        extension = run_grid(executor, output, freeze, cases, remaining)
    ledger = []
    for h in cases:
        cells = known[h] | extension[h]
        weights = {F(record["p_B"]) for record in cells.values()}
        require(len(cells) == len(full_grid) and weights == {F(anchors[h]["p_B"])},
                "Incomplete capture or B weight mismatch")
        ledger.append({"id": h, "p_B": anchors[h]["p_B"], "world_occurrences": counts[h],
                       "observed_local": cases[h][2].local,
                       "cells": {key: record["data"] for key, record in cells.items()}})
    w2.write_lines(output / "history-ledger.jsonl.gz", ledger)
    w2.write_lines(output / "world-join.jsonl.gz", joined)
    files = {name: file_sha(output / name) for name in (
        "history-ledger.jsonl.gz", "world-join.jsonl.gz", "anchor-regression.json")}
    write_json(output / "capture.json", {"freeze": freeze, "histories": len(ledger),
                                        "cells": len(full_grid), "files": files,
                                        "new_worlds": 0, "model_requests": 0}, pretty=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "anchors", "execute", "summarize", "verify"))
    parser.add_argument("--freeze")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    design, config, study, joined, cases, counts, anchors, binding = load_inputs()
    if args.mode == "seal":
        require(not INPUTS.exists(), "Input manifest already exists")
        write_json(INPUTS, binding, pretty=True)
        return
    require(args.freeze and args.out and args.workers > 0, "Supply a freeze, output directory and positive worker count")
    require(np.__version__ == "2.3.5" and isinstance(np.random.default_rng().bit_generator, np.random.PCG64),
            "Reproduce with NumPy 2.3.5 / PCG64")
    freeze, output = check_freeze(args.freeze, binding), args.out
    from bmm_ftmr_budget_staircase_stats import summarize_capture, verify_capture
    with one_writer(output):
        if args.mode in {"anchors", "execute"}:
            execute(output, freeze, design, config, joined, cases, counts, anchors, args.workers, args.mode == "anchors")
            if args.mode == "execute":
                summarize_capture(output, design, freeze, joined, counts)
        elif args.mode == "summarize":
            require(not (output / "summary.json").exists(), "Summary already exists; use verify")
            summarize_capture(output, design, freeze, joined, counts)
        else:
            verify_capture(output, design, freeze, study, joined, cases, counts, anchors)


if __name__ == "__main__":
    main()
