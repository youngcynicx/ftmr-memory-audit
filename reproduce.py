"""Reproduce the paper's analyses from the archived synthetic observations."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "projects/bayesian-memory-maze/paper"
ARTICLE = ROOT / "submission/ieee_access"
STAIRS = ARTICLE / "budget_staircase"
EXTENSION = STAIRS / "extension_15_20"
sys.path[:0] = [str(ROOT / "scripts"), str(EXTENSION)]


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def verify_files():
    records = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in records:
        digest, name = line.split("  ", 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch in {name}")
    print(f"Verified {len(records)} archived files.")


def compare(actual, expected, where):
    if isinstance(actual, dict) and isinstance(expected, dict) and actual.keys() == expected.keys():
        for key in actual:
            compare(actual[key], expected[key], f"{where}/{key}")
    elif isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
        for index, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{where}/{index}")
    elif isinstance(actual, float) and isinstance(expected, (int, float)):
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"{where}: {actual} differs from {expected}")
    elif actual != expected:
        raise ValueError(f"Archived result differs at {where}")


def compare_report(result, archive, label):
    compare(result, {key: archive[key] for key in result}, label)
    print(f"Verified {label}.", flush=True)


def replay_model():
    from bmm_ftmr_live_env import Environment
    from export_replay import conduct

    directory = PAPER / "natural-api"
    environment = Environment(read(directory / "design-b.json"))
    decisions = {(r["scene"], r["decision"]): r for r in rows(directory / "b-results/decisions.jsonl")}
    scenes = read(directory / "scenes-b.json")["scenes"]
    saved = rows(directory / "b-results/pairs.jsonl.gz")

    def choose(scene, decision, public):
        row = decisions.pop((scene, decision))
        return row["response"], row["request"], None

    forks = 0
    for scene, record in zip(scenes, saved, strict=True):
        pair = conduct(environment, scene, choose)
        compare(pair, {key: record[key] for key in pair}, f"model scene {scene['index']}")
        forks += pair["forked"]
    if decisions or len(scenes) != 32 or forks != 10:
        raise ValueError("Decision replay coverage differs from the archived roster")
    print(f"Replayed {len(scenes)} model pairs, including {forks} forks, from saved decisions.")


def history_records(directory):
    return {r["id"]: r for r in rows(directory / "results/history-ledger.jsonl.gz")}


def check_tables(directory, ledger, counts):
    import make_outputs
    import export_tables_and_figure

    summary, gates = export_tables_and_figure.load_results(directory / "results")
    traces = rows(directory / "results/path-gates.jsonl.gz")
    if {r["id"] for r in traces} != set(ledger) or len(traces) != len(ledger):
        raise ValueError("Path accounting does not cover every history exactly once")
    for cell, scopes in gates.items():
        for scope, expected in scopes.items():
            weighted = []
            for row in traces:
                identity = row["id"]
                weight = counts[identity]
                if scope == "B":
                    weight *= Fraction(ledger[identity]["p_B"])
                if weight:
                    weighted.append((weight, row["cells"][cell][scope]))
            denominator = math.fsum(w for w, _ in weighted)
            actual = {key: math.fsum(float(w * Fraction(record[key])) for w, record in weighted)
                      / denominator for key in expected}
            compare(actual, expected, f"{cell}/{scope} path probabilities")
    with TemporaryDirectory() as work:
        output = Path(work)
        if directory == STAIRS:
            export_tables_and_figure.export_csv(summary, gates, output)
        else:
            make_outputs.export_csv(output, summary, gates)
        for original in (directory / "tables").glob("*.csv"):
            if (output / original.name).read_text(encoding="utf-8") != original.read_text(encoding="utf-8"):
                raise ValueError(f"Regenerated table differs at {original}")
    print(f"Verified path probabilities and CSV tables for {directory.name}.", flush=True)


def statistics():
    import bmm_ftmr_analysis as sequence
    import bmm_ftmr_budget_factorial as factorial
    import bmm_ftmr_budget_staircase_stats as staircase
    import run_extension

    validation = PAPER / "validation"
    design = read(validation / "design.json")
    scores = read(validation / "results/world-scores.json")["worlds"]
    sequence.audit_ledger(validation / "results/ledger.jsonl.gz", scores, design["arms"])
    compare_report(sequence.analyze(design, scores), read(validation / "results/analysis.json"),
                   "full-sequence scores and intervals")
    ablation = ARTICLE / "ablation"
    joined = rows(ablation / "results/world-join.jsonl.gz")
    counts = Counter(r["history"] for r in joined if r["history"] is not None)
    if (len(joined), counts.total(), len(counts)) != (1200, 313, 72):
        raise ValueError("World and history denominators differ")
    for directory in (STAIRS, EXTENSION):
        compare(rows(directory / "results/world-join.jsonl.gz"), joined, "paired world roster")
    report = factorial.analysis(read(ablation / "design.json"), joined, history_records(ablation),
                                counts, grouped=True)
    compare_report(report, read(ablation / "results/summary.json"), "four budget cells")
    low = history_records(STAIRS)
    low_design = read(STAIRS / "design.json")
    report = staircase.analysis(low_design, joined, low, counts, grouped=True)
    compare_report(report, read(STAIRS / "results/summary.json"), "local allowances 3 through 7")
    saved = read(EXTENSION / "results/summary.json")
    high = history_records(EXTENSION)
    report = run_extension.analyze(read(EXTENSION / "design.json"), low_design, saved["freeze"],
                                   joined, high, counts, low, grouped=True)
    compare_report(report, saved, "local allowances 15 and 20 crossed with global balances")
    check_tables(STAIRS, low, counts)
    check_tables(EXTENSION, high, counts)


def replay_policy(history_index, allowance):
    import bmm_ftmr_budget_staircase as staircase
    import bmm_w2_risk as w2
    from bmm_g5a_model import Frame

    directory = STAIRS if allowance <= 7 else EXTENSION
    ledger = history_records(directory)
    identity = sorted(ledger)[history_index]
    study_dir = PAPER / "w2-risk"
    source = next(r for r in rows(study_dir / "results/world-ledger.jsonl.gz") if r["history"] == identity)
    events = w2.prefix_events(source["prefix"])
    record = ledger[identity]
    cell = record["cells"][f"natural_q1_L{allowance}"]
    root = Frame(**cell["public_frame"])
    staircase.init_worker(read(study_dir / "design.json"), root.global_left)
    study = staircase.worker_study
    trees, edits = staircase.plan_public(study.cfg, study.d2, "natural_q1", root, events)
    weight, rebuilt = staircase.score_private(study, "natural_q1", root, events, trees, edits)
    compare(json.loads(json.dumps(rebuilt)), cell, "policy tree, scores, and trigger paths")
    compare(str(weight), record["p_B"], "initial B weight")
    print(f"Rebuilt all three policy trees for {identity} at local allowance {allowance}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "model", "statistics", "figures", "policy"))
    parser.add_argument("--history", type=int, choices=range(72), default=0, metavar="0..71")
    parser.add_argument("--allowance", type=int, choices=(3, 4, 5, 6, 7, 15, 20), default=5)
    args = parser.parse_args()
    if args.action == "verify":
        verify_files()
    elif args.action == "model":
        replay_model()
    elif args.action == "statistics":
        statistics()
    elif args.action == "policy":
        replay_policy(args.history, args.allowance)
    else:
        runpy.run_path(str(ARTICLE / "make_figures.py"), run_name="__main__")
        print(f"Rebuilt the figures and numerical tables under {ARTICLE}.")


if __name__ == "__main__":
    main()
