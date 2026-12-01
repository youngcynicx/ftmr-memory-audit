"""Capture and independently replay the single frozen FTMR validation cohort."""

import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
import gzip
import json
import math
from pathlib import Path
from secrets import token_hex
import time

import numpy as np

from bmm_ftmr_planner import COST, OBSERVATIONS, PROBE, Planner, Task, closed, observe, release
from bmm_g3_protocol import ROOT, canonical, file_sha, git, one_writer, read_json, write_json
from bmm_g3_world import SCALE, FixedWorld, priority
from bmm_g4_config import Configuration, DIR as G4
from bmm_g4_development import world_laws
from bmm_v4_model import STATES, Observation
from bmm_v4_world import claim_version


VALIDATION = ROOT / "projects/bayesian-memory-maze/paper/validation"
DESIGN = VALIDATION / "design.json"
MANIFEST = VALIDATION / "worlds.json"
DEV_RECORD = VALIDATION / "development.json"
G5 = VALIDATION.parents[1] / "g5-a"
FROZEN_PATHS = (
    DESIGN, MANIFEST, DEV_RECORD, VALIDATION / "PROTOCOL.md",
    ROOT / "scripts/bmm_ftmr_planner.py", ROOT / "scripts/bmm_ftmr_validation.py",
    ROOT / "scripts/bmm_ftmr_analysis.py", ROOT / "tests/acceptance/ftmr_validation.py",
)
COUNTS = (
    "completed", "cost", "diagnostic_cost", "probe_uses", "audit_uses", "correct_revision",
    "false_revision", "missed_revision", "stale_start", "stale_prefixes", "prefixes",
    "repair_opportunity_tasks", "repair_opportunity_prefixes", "exogenous_switches",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identities(design, split):
    return [(condition, index) for condition in design["conditions"]
            for index in range(design["worlds_per_condition"][split])]


def manifest(design):
    require(not MANIFEST.exists(), "The world manifest already exists")
    pools = {split: [{"condition": condition, "index": index, "key": token_hex(32)}
                     for condition, index in identities(design, split)]
             for split in design["namespaces"]}
    write_json(MANIFEST, {"namespaces": design["namespaces"], "pools": pools}, pretty=True)


def read_rows(design, split, pilot):
    roster = read_json(MANIFEST)
    require(roster["namespaces"] == design["namespaces"], "Namespaces do not match")
    seen = set()
    for group, rows in roster["pools"].items():
        require([(row["condition"], row["index"]) for row in rows] == identities(design, group),
                "World names or counts do not match the protocol")
        for row in rows:
            key = bytes.fromhex(row["key"])
            require(len(key) == 32 and key not in seen, "World keys must be distinct and 256 bit")
            seen.add(key)
    rows = roster["pools"][split]
    return [row for row in rows if not pilot or row["index"] in design["pilot_indices_per_condition"]]


def check_release(freeze):
    require(freeze is not None, "Evaluation requires a committed freeze")
    commit = git("rev-parse", "--verify", f"{freeze}^{{commit}}").decode().strip()
    git("merge-base", "--is-ancestor", commit, "HEAD")
    for path in FROZEN_PATHS:
        sealed = git("show", f"{commit}:{path.relative_to(ROOT).as_posix()}")
        require(sealed == path.read_bytes().replace(b"\r\n", b"\n"), f"Frozen input changed: {path.name}")
    require(read_json(DEV_RECORD)["eligible"], "The development receipt did not release the cohort")
    return commit


def context(design):
    cfg = Configuration()
    study = read_json(G4 / "G4-EXPERIMENT-REGISTRY.json")["g4_b"]
    registered = read_json(G5 / "G5-A-REGISTRY.json")["additional_cue"]["signal_1_percent"]
    require(cfg.doors == design["task_doors"] and design["conditions"] == study["condition_order"]
            and design["global_budget"] == study["primary_budget"], "Original world design differs")
    require(design["signals"] == {"D0": registered["blind_control"], "D2": registered["D2"]},
            "Probe table differs from G5-A")
    return cfg, world_laws(cfg, study), Planner(cfg.factory.fitted_model, design["signals"])


def world_for(design, laws, row, split):
    condition = row["condition"]
    return FixedWorld(laws[condition][0], design["namespaces"][split], design["conditions"].index(condition),
                      row["index"], row["key"], len(design["task_doors"]))


def reveal(world, tick, task, action, occurrence, index, signal):
    evidence_id = f"task:{tick}:step:{index}"
    if action != PROBE:
        return world.reveal(tick, action, task.door, task.memory_mode, occurrence, evidence_id=evidence_id)
    rule, north, east = STATES[world.states[tick]]
    jam = north if task.door == "N" else east
    threshold = math.ceil(Fraction(SCALE * signal[2 * rule + jam], 100))
    result = int(priority(world.key, "observation", tick, action, occurrence) < threshold)
    return Observation(evidence_id, tick, task.door, action, task.memory_mode, result)


def same_belief(left, right):
    require(len(left) == len(right) == len(STATES) and
            all(math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-12
                for a, b in zip(left, right, strict=True)), "Live and hypothetical belief updates disagree")


def setup_task(planner, tracker, regime, task, remaining, left, intervention, depth, next_door):
    if not task.budget:
        return None
    return planner.solve(tracker, regime, task, remaining, left, intervention, next_door if depth == 2 else None)


def apply_observation(tracker, event, emissions, occurrence):
    observe(tracker, event, emissions)
    if event.action == "attempt" and occurrence == 1:
        before = tracker.belief
        observe(tracker, event, emissions)
        require(tracker.belief is before, "Duplicate evidence changed the posterior")


def episode(cfg, planner, design, arm, acquired, observe_world):
    method, depth, regime, intervention = design["arms"][arm]
    tracker = cfg.make(method)
    global_left = design["global_budget"]
    versions = [claim_version(0, 0, 0, (door["evidence_id"] for door in acquired["doors"]))]
    records, predicted_start = [], None
    doors = design["task_doors"]
    for tick, door in enumerate(doors, 1):
        start = tracker.start(tick)
        if predicted_start is not None:
            same_belief(start, predicted_start)
        left = len(doors) - tick + 1
        preset = release(global_left, left, intervention)
        state = Task(door, preset, versions[-1]["mode"])
        solution = setup_task(planner, tracker, regime, state, global_left, left, intervention, depth,
                              doors[tick] if tick < len(doors) else None)
        node_index, report, occurrences = 0, None, Counter()
        task = {"tick": tick, "door": door, "allocated": preset, "global_before": global_left,
                "version_before": versions[-1]["version"], "prior": list(start), "steps": []}
        while state.budget:
            action = solution.action(node_index)
            index = len(task["steps"]) + 1
            row = {"before": state.budget, "global_before": global_left, "version": versions[-1]["version"],
                   "legal": state.legal(), "action": action}
            answer = -1
            if action in OBSERVATIONS:
                occurrences[action] += 1
                event = observe_world(tick, state, action, occurrences[action], index, design["signals"][regime])
                apply_observation(tracker, event, planner.emissions[regime], occurrences[action])
                row["observation"] = asdict(event)
                answer = event.result
                if action == "rule_audit":
                    report = event
            if action == "revise":
                require(report is not None and report.tick == tick and report.result == state.audit_report,
                        "Write lacks a fresh scoped report")
                row["revision"] = len(versions)
                versions.append(claim_version(len(versions), report.result, tick, (report.evidence_id,)))
            global_left -= COST[action]
            state = state.after(action, answer)
            node_index = solution.after(node_index, action, answer)
            require(state == solution.graph.frames[node_index] and 0 <= state.budget <= global_left,
                    "Public task frame or global ledger disagrees with the planning tree")
            expected = np.asarray(start) * solution.graph.factor[node_index]
            same_belief(tracker.belief, expected / expected.sum())
            row.update(after=state.budget, global_after=global_left, posterior=list(tracker.belief))
            task["steps"].append(row)
            if closed(state, action, answer):
                break
        predicted_start = solution.forecast.get(node_index) if solution is not None else None
        tracker.close()
        task.update(global_after=global_left, version_after=versions[-1]["version"])
        records.append(task)
    return {"acquired": acquired, "versions": versions, "tasks": records}


def can_repair(frame, global_left):
    legal = frame.legal()
    available = min(frame.budget, global_left)
    return ("rule_audit" in legal and available >= 4) or ("revise" in legal and available >= 2)


def score_trace(cfg, planner, design, arm, world, ledger, *, replay):
    """Reconstruct budgets, authority and outcomes from the recorded steps."""
    method, depth, regime, intervention = design["arms"][arm]
    tracker = cfg.make(method) if replay else None
    versions = ledger["versions"]
    acquired = world.acquired()
    require(ledger["acquired"] == acquired and versions[0] == claim_version(
        0, 0, 0, (door["evidence_id"] for door in acquired["doors"])), "Invalid acquired version")
    doors, remaining, version = design["task_doors"], design["global_budget"], 0
    totals = Counter(dict.fromkeys(COUNTS, 0))
    for tick, (door, task) in enumerate(zip(doors, ledger["tasks"], strict=True), 1):
        left = len(doors) - tick + 1
        allocated = release(remaining, left, intervention)
        frame = Task(door, allocated, versions[version]["mode"])
        require((task["tick"], task["door"], task["allocated"], task["global_before"], task["version_before"])
                == (tick, door, allocated, remaining, version), "Task start does not match budget or version")
        rule = STATES[world.states[tick]][0]
        start_stale = frame.memory_mode != rule
        totals["stale_start"] += start_stale
        totals["exogenous_switches"] += rule != STATES[world.states[tick - 1]][0]
        node_index, last_report, counts = 0, None, Counter()
        terminal, repaired, opportunity = not allocated, False, False
        if replay:
            same_belief(tracker.start(tick), task["prior"])
            solved = setup_task(planner, tracker, regime, frame, remaining, left, intervention, depth,
                                doors[tick] if tick < len(doors) else None)
        for index, step in enumerate(task["steps"], 1):
            action = step["action"]
            require(not terminal and step["before"] == frame.budget and step["global_before"] == remaining
                    and step["version"] == version and tuple(step["legal"]) == frame.legal()
                    and action in frame.legal(), "Invalid, unaffordable or post-terminal action")
            if replay:
                require(solved.action(node_index) == action, "Public planner rebuilt a different action")
            available = can_repair(frame, remaining)
            totals["repair_opportunity_prefixes"] += available
            opportunity |= available
            totals["prefixes"] += 1
            totals["stale_prefixes"] += frame.memory_mode != rule
            totals["probe_uses"] += action == PROBE
            totals["audit_uses"] += action == "rule_audit"
            totals["diagnostic_cost"] += COST[action] if action in ("probe_other", "lock_test", PROBE, "rule_audit") else 0
            outcome = -1
            if action in OBSERVATIONS:
                counts[action] += 1
                expected = reveal(world, tick, frame, action, counts[action], index, design["signals"][regime])
                actual = Observation(**step["observation"])
                require(expected == actual, "Public observation does not match its event address")
                outcome = actual.result
                if action == "rule_audit":
                    last_report = actual
                if replay:
                    apply_observation(tracker, actual, planner.emissions[regime], counts[action])
            else:
                require("observation" not in step, "A non-observation action emitted an observation")
            if action == "revise":
                require(last_report is not None and last_report.tick == tick and last_report.result == frame.audit_report,
                        "Replayed revision lacks a fresh report")
                version += 1
                require(step["revision"] == version and versions[version] == claim_version(
                    version, frame.audit_report, tick, (last_report.evidence_id,)), "Invalid version or audit provenance")
                repaired = frame.memory_mode != rule
                totals["correct_revision"] += repaired
                totals["false_revision"] += not repaired
            next_frame = frame.after(action, outcome)
            remaining -= COST[action]
            totals["cost"] += COST[action]
            require(0 <= next_frame.budget <= remaining and step["after"] == next_frame.budget
                    and step["global_after"] == remaining, "Unbalanced action cost")
            if replay:
                same_belief(tracker.belief, step["posterior"])
                node_index = solved.after(node_index, action, outcome)
            terminal = closed(next_frame, action, outcome)
            totals["completed"] += action == "attempt" and outcome == 1
            frame = next_frame
        require(terminal and (task["global_after"], task["version_after"]) == (remaining, version),
                "Task did not end at its recorded balance and version")
        totals["repair_opportunity_tasks"] += opportunity
        totals["missed_revision"] += start_stale and not repaired
        if replay:
            tracker.close()
    require(version == len(versions) - 1 and totals["cost"] + remaining == design["global_budget"],
            "Whole-world version or cost mismatch")
    first_state = STATES[world.states[1]]
    initial_b = first_state[0] != versions[0]["mode"] and not first_state[1 + (doors[0] == "E")]
    return {**dict(totals), "tasks": len(doors), "initial_B": int(initial_b),
            "utility_thirds": 3 * totals["completed"] - totals["false_revision"]}


def shard_path(output, row):
    return output / "worlds" / f'{row["condition"]}-{row["index"]:03}.json.gz'


def world_identity(row):
    return {name: row[name] for name in ("condition", "index")}


def capture(cfg, laws, planner, design, split, rows, output, freeze, pilot):
    started = time.monotonic()
    provenance = {"split": split, "freeze": freeze, "manifest_sha256": file_sha(MANIFEST),
                  "design_sha256": file_sha(DESIGN),
                  "source_sha256": [file_sha(Path(__file__)), file_sha(ROOT / "scripts/bmm_ftmr_planner.py")]}
    for count, row in enumerate(rows, 1):
        path = shard_path(output, row)
        if path.exists():
            saved = read_json(path)
            require(saved["provenance"] == provenance and saved["world"] == world_identity(row),
                    "Checkpoint is from a different input or implementation")
            continue
        before = time.monotonic()
        world = world_for(design, laws, row, split)

        def public_observation(*args):
            return reveal(world, *args)

        traces, scores = {}, {}
        for arm in design["arms"]:
            ledger = episode(cfg, planner, design, arm, world.acquired(), public_observation)
            traces[arm] = ledger
            scores[arm] = score_trace(cfg, planner, design, arm, world, ledger, replay=False)
        write_json(path, {"provenance": provenance, "world": world_identity(row), "states": world.states,
                          "arms": traces, "scores": scores, "capture_seconds": time.monotonic() - before})
        if count in (1, len(rows)) or count % 8 == 0:
            print(f"{split}: {count}/{len(rows)} checkpoints, {time.monotonic() - started:.1f}s", flush=True)
    if not pilot:
        seal_capture(rows, output, provenance)


def seal_capture(rows, output, provenance):
    list_path, ledger_path = output / "world-scores.json", output / "ledger.jsonl.gz"
    require(not list_path.exists() and not ledger_path.exists(), "Capture has already been sealed")
    scores = []
    with ledger_path.open("xb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", filename="", mtime=0) as target:
        for row in rows:
            shard = read_json(shard_path(output, row))
            scores.append({"world": shard["world"], "arms": shard["scores"]})
            target.write(canonical(shard) + b"\n")
    write_json(list_path, {"provenance": provenance, "worlds": scores})
    write_json(output / "capture.json", {**provenance, "worlds": len(rows), "sequences": 6 * len(rows),
                                         "ledger_sha256": file_sha(ledger_path), "scores_sha256": file_sha(list_path)},
               pretty=True)


def replay_capture(cfg, laws, planner, design, split, rows, output, freeze, pilot):
    report_path = output / ("pilot-replay.json" if pilot else "replay.json")
    require(not report_path.exists(), "This capture already has a replay receipt")
    started = time.monotonic()
    timings = []

    def check(row, shard):
        before = time.monotonic()
        world = world_for(design, laws, row, split)
        require(shard["world"] == world_identity(row) and tuple(shard["states"]) == world.states
                and shard["provenance"]["freeze"] == freeze, "Reconstructed world or freeze differs")
        scores = {arm: score_trace(cfg, planner, design, arm, world, shard["arms"][arm], replay=True)
                  for arm in design["arms"]}
        require(scores == shard["scores"], "Independent world scores do not match")
        timings.append({"world": shard["world"], "capture": shard["capture_seconds"], "replay": time.monotonic() - before})
        if len(timings) == 1 or len(timings) % 16 == 0:
            print(f"{split} replay: {len(timings)}/{len(rows)} worlds", flush=True)
        return {"world": shard["world"], "arms": scores}

    if pilot:
        for row in rows:
            check(row, read_json(shard_path(output, row)))
    else:
        receipt = read_json(output / "capture.json")
        path, scores_path = output / "ledger.jsonl.gz", output / "world-scores.json"
        require(file_sha(path) == receipt["ledger_sha256"] and file_sha(scores_path) == receipt["scores_sha256"],
                "Sealed capture digest differs")
        with gzip.open(path, "rt", encoding="utf-8") as file:
            verified = [check(row, shard) for row, shard in zip(rows, map(json.loads, file), strict=True)]
        require(verified == read_json(scores_path)["worlds"], "Score file differs from replay")
    receipt = {"worlds": len(timings), "sequences": 6 * len(timings), "freeze": freeze,
               "elapsed_seconds": time.monotonic() - started, "timings": timings, "status": "verified"}
    write_json(report_path, receipt, pretty=True)
    print(f"Verified {receipt['sequences']} complete sequences", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("manifest", "capture", "replay"))
    parser.add_argument("--split", choices=("development", "evaluation"), default="development")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--freeze")
    args = parser.parse_args()
    design = read_json(DESIGN)
    if args.mode == "manifest":
        manifest(design)
        return
    require(args.out is not None and (not args.pilot or args.split == "development"), "Specify an eligible output")
    freeze = check_release(args.freeze) if args.split == "evaluation" else None
    rows = read_rows(design, args.split, args.pilot)
    cfg, laws, planner = context(design)
    with one_writer(args.out):
        runner = capture if args.mode == "capture" else replay_capture
        runner(cfg, laws, planner, design, args.split, rows, args.out, freeze, args.pilot)


if __name__ == "__main__":
    main()
