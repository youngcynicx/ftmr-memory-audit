"""Capture the fixed W2 prefix cohort and score its exact archived-policy continuations."""

import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
import gzip
import json
from pathlib import Path
from secrets import token_hex
import time

import numpy as np

from bmm_ftmr_planner import Task, closed, release
from bmm_ftmr_validation import apply_observation, context, reveal, same_belief, setup_task, world_for
from bmm_g3_protocol import ROOT, canonical, file_sha, git, one_writer, read_json, sha, write_json
from bmm_g41_ledger import w2_rates
from bmm_g4_config import DIR as G4
from bmm_g4_reference import forward
from bmm_g5a_model import COST, METRICS, OBSERVATIONS, PROBE, Contract, Frame, bridge
from bmm_g5a_plan import Planner
from bmm_g5a_score import ReferenceScorer, as_frame
from bmm_g5b_audit import AUDIT, hierarchy_at_root, integrate, pack, prefix_contribution, public_frame, require, score, splice_audit, triggers
from bmm_g3_policy import model_from_rates
from bmm_v4_model import Observation, STATES, normalize
from bmm_v4_world import claim_version


PAPER = ROOT / "projects/bayesian-memory-maze/paper"
DIRECTORY = PAPER / "w2-risk"
DESIGN = DIRECTORY / "design.json"
MANIFEST = DIRECTORY / "worlds.json"
TEST = ROOT / "tests/acceptance/ftmr_w2_risk.py"
REGISTRY = PAPER.parent / "g5-a/G5-A-REGISTRY.json"
PREFIX_DESIGN = PAPER / "validation/design.json"
SOURCES = (DESIGN, MANIFEST, DIRECTORY / "PROTOCOL.md", DIRECTORY / "preflight.json", TEST,
           ROOT / "scripts/bmm_w2_risk.py", ROOT / "scripts/bmm_w2_risk_stats.py")
ARMS = ("D0", "D2", "audit")
SCOPES = ("overall", "B")


def freeze_inputs(ref):
    freeze = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    git("merge-base", "--is-ancestor", freeze, "HEAD")
    config = read_json(DESIGN)
    for path in SOURCES:
        blob = git("show", f"{freeze}:{path.relative_to(ROOT).as_posix()}")
        require(blob == path.read_bytes().replace(b"\r\n", b"\n"), f"Changed frozen file: {path}")
    protected = ("scripts/", "projects/bayesian-memory-maze/g4/", "projects/bayesian-memory-maze/g5-a/",
                 "projects/bayesian-memory-maze/g5-b/", "reports/ftmr-v4-g3/",
                 PREFIX_DESIGN.relative_to(ROOT).as_posix())
    require(not git("diff", "--name-only", "--diff-filter=DMRTUXB", config["draft"], "--", *protected),
            "Archived policy, calibration, or scorer files changed")
    receipt = read_json(DIRECTORY / "preflight.json")
    require(receipt["status"] == "verified" and receipt["new_worlds_at_preflight"] == 0, "Preflight not verified")
    return freeze, config


def roster(config):
    data = read_json(MANIFEST)
    rows = data["worlds"]
    require(data["namespace"] == config["namespace"] and data["condition"] == config["condition"]
            and [row["index"] for row in rows] == list(range(config["worlds"])), "Manifest differs from the fixed roster")
    keys = [bytes.fromhex(row["key"]) for row in rows]
    require(set(row["condition"] for row in rows) == {"W2"} and len(set(keys)) == len(keys)
            and all(len(key) == 32 for key in keys), "Invalid independent W2 keys")
    older = read_json(PAPER / "validation/worlds.json")["pools"]
    require(not {row["key"] for row in rows}.intersection(
        row["key"] for split in older.values() for row in split), "Key repeats the earlier full-sequence study")
    return rows


def create_manifest(config):
    require(not MANIFEST.exists(), "The single predeclared manifest already exists")
    rows = [{"condition": config["condition"], "index": index, "key": token_hex(32)}
            for index in range(config["worlds"])]
    write_json(MANIFEST, {"namespace": config["namespace"], "condition": config["condition"], "worlds": rows}, pretty=True)
    roster(config)


class Study:
    def __init__(self, config):
        self.config = config
        self.prefix_design = read_json(PREFIX_DESIGN)
        self.cfg, self.laws, self.online = context(self.prefix_design)
        require(self.prefix_design["arms"][config["prefix_arm"]] == ["hierarchical", 2, "D0", 1]
                and self.prefix_design["signals"]["D0"] == [50] * 4, "Prefix policy differs from frozen H0-R1")
        require(len(self.cfg.doors) == 12 and self.cfg.doors[3:5] == "NE"
                and config["cut_tick"] == 4 and (config["current_door"], config["next_door"]) == ("N", "E")
                and (config["current_local"], config["suffix_global"], config["next_local_cap"]) == (5, 10, 5)
                and config["arms"] == list(ARMS) and config["worlds"] == 1200, "Scope differs from the registered W2 cut")
        self.g5 = read_json(REGISTRY)
        self.d2 = self.g5["additional_cue"]["signal_1_percent"]["D2"]
        require(self.d2 == self.prefix_design["signals"]["D2"], "D2 emission mismatch")
        self.rates = w2_rates(self.cfg, read_json(G4 / "G4-EXPERIMENT-REGISTRY.json")["g4_b"])
        self.truth_model = model_from_rates(self.cfg.emissions, self.rates, exact=True)
        self.matrix = self.truth_model.transition
        self.suffix_engines = {}
        self.world_design = {**self.prefix_design, "namespaces": {"risk": config["namespace"]}}

    def world(self, row):
        return world_for(self.world_design, self.laws, row, "risk")

    def suffix(self, doors):
        if doors not in self.suffix_engines:
            signals = (("D0", None), ("D2", self.d2))
            self.suffix_engines[doors] = (
                {arm: Contract(self.cfg.emissions, signal, doors, 5) for arm, signal in signals},
                {arm: ReferenceScorer(self.cfg.emissions, signal, doors, 5, (self.matrix,)) for arm, signal in signals},
            )
        return self.suffix_engines[doors]


def collect_prefix(study, acquired, observe_world):
    """Use the sealed online functions and stop after task four's first paid step."""
    cfg, planner = study.cfg, study.online
    draft = study.prefix_design
    method, depth, regime, extra = draft["arms"][study.config["prefix_arm"]]
    tracker = cfg.make(method)
    remaining = draft["global_budget"]
    versions = [claim_version(0, 0, 0, (door["evidence_id"] for door in acquired["doors"]))]
    records, forecast = [], None
    cut = study.config["cut_tick"]
    for tick, door in enumerate(cfg.doors[:cut], 1):
        start = tracker.start(tick)
        if forecast is not None:
            same_belief(start, forecast)
        left = len(cfg.doors) - tick + 1
        allocated = release(remaining, left, extra)
        frame = Task(door, allocated, versions[-1]["mode"])
        solution = setup_task(planner, tracker, regime, frame, remaining, left, extra, depth, cfg.doors[tick])
        node, report, occurrences = 0, None, Counter()
        steps = []
        task = {"tick": tick, "door": door, "allocated": allocated, "global_before": remaining,
                "version_before": versions[-1]["version"], "steps": steps}
        while frame.budget:
            action = solution.action(node)
            index = len(steps) + 1
            step = {"before": frame.budget, "global_before": remaining, "version": versions[-1]["version"],
                    "legal": frame.legal(), "action": action}
            outcome = -1
            if action in OBSERVATIONS:
                occurrences[action] += 1
                event = observe_world(tick, frame, action, occurrences[action], index, draft["signals"][regime])
                apply_observation(tracker, event, planner.emissions[regime], occurrences[action])
                step["observation"] = asdict(event)
                outcome = event.result
                if action == AUDIT:
                    report = event
            if action == "revise":
                require(report is not None and report.tick == tick and report.result == frame.audit_report,
                        "Prefix write lacks fresh authorization")
                step["revision"] = len(versions)
                versions.append(claim_version(len(versions), report.result, tick, (report.evidence_id,)))
            remaining -= COST[action]
            frame = frame.after(action, outcome)
            node = solution.after(node, action, outcome)
            require(frame == solution.graph.frames[node] and 0 <= frame.budget <= remaining,
                    "Prefix ledger or hypothetical budget differs")
            mass = np.asarray(start) * solution.graph.factor[node]
            same_belief(tracker.belief, mass / mass.sum())
            step.update(after=frame.budget, global_after=remaining)
            steps.append(step)
            if tick == cut or closed(frame, action, outcome):
                break
        forecast = solution.forecast.get(node) if solution is not None else None
        tracker.close()
        task.update(global_after=remaining, version_after=versions[-1]["version"])
        records.append(task)
    return {"acquired": acquired, "versions": versions, "tasks": records}


def classify(prefix, config):
    final = prefix["tasks"][-1]
    if not final["steps"]:
        return "no_action"
    first, = final["steps"]
    if first["action"] != "attempt":
        return "other_first_action"
    if first["observation"]["result"]:
        return "first_attempt_success"
    return "eligible" if final["global_after"] >= config["suffix_global"] else "insufficient_global_after_failure"


def prefix_events(prefix):
    events = tuple(Observation(**step["observation"]) for task in prefix["tasks"]
                   for step in task["steps"] if "observation" in step)
    require(len(events) == len({obs.evidence_id for obs in events}), "Duplicate public evidence in the prefix ledger")
    return tuple(obs for obs in events if obs.action != PROBE)


def is_b(state, root):
    return state[0] != root.memory and state[1 + (root.door == "E")] == 0


def independent_splice(reference, root, joint, baseline, candidate):
    edits = {}

    def visit(runtime, original, proposed, prefix):
        if original is None or proposed is None:
            require(original is proposed, "Termination changed off the trigger")
            return
        frame = public_frame(runtime)
        task, public, _, posterior = runtime
        action, replies = original
        if triggers(root, frame, prefix, action, reference._legal(task, public)):
            require(proposed[0] == AUDIT, "Eligible retry was not replaced by an audit")
            chosen, values = reference.optimum(frame, posterior)
            require(chosen == action and integrate(reference, frame, posterior, proposed)[0] == values[AUDIT],
                    "Audit subtree differs from the independent hierarchical evaluation")
            edits[prefix] = (frame, original, proposed)
            return
        require(action == proposed[0] and tuple(reply for reply, _ in replies) == tuple(reply for reply, _ in proposed[1]),
                "An untriggered decision changed")
        candidate_children = dict(proposed[1])
        for reply, _, conditional in reference._weighted_responses(public, posterior, action):
            after, _ = reference._step(*runtime[:3], action, reply, conditional)
            visit(after, dict(replies)[reply], candidate_children[reply], (*prefix, (task, action, reply)))

    visit((0, as_frame(root), root.global_left, joint), baseline, candidate, ())
    return edits


def evaluate(study, root, events, tick):
    """Plan with public history, then score under W2 over all hidden states and responses."""
    doors = root.door, study.cfg.doors[tick]
    contracts, scoring_engines = study.suffix(doors)
    joint, matrices = hierarchy_at_root(study.cfg, events, tick)
    posterior = normalize(forward(study.cfg.emissions, study.rates, events, tick))
    b_mass = sum(Fraction(p) for state, p in zip(STATES, posterior, strict=True) if is_b(state, root))
    scopes = {"overall": (posterior,)}
    if b_mass:
        scopes["B"] = (tuple(p / b_mass if is_b(state, root) else Fraction(0)
                             for state, p in zip(STATES, posterior, strict=True)),)

    public_bridge = bridge(joint, matrices)
    trees, references = {}, {}
    for arm, signal in (("D0", None), ("D2", study.d2)):
        planner = Planner(contracts[arm], public_bridge)
        solution = planner.solve(root)
        selected = trees[arm] = solution.continuations[solution.chosen]
        reference = references[arm] = ReferenceScorer(study.cfg.emissions, signal, doors, 5, matrices)
        require(reference.read_tree(root, joint, selected) == solution.values[solution.chosen],
                "Independent exact expectation disagrees with the selected plan")
    trees["audit"] = splice_audit(planner, root, trees["D2"])
    edits = independent_splice(references["D2"], root, joint, trees["D2"], trees["audit"])
    scores = {scope: {arm: score(scoring_engines["D2" if arm == "audit" else arm], root, belief, trees[arm])
                      for arm in ARMS} for scope, belief in scopes.items()}
    parts = [{"steps": trace, "frame": asdict(edit[0]),
              **{scope: prefix_contribution(scoring_engines["D2"], root, belief, trace, edit)
                 for scope, belief in scopes.items()}} for trace, edit in edits.items()]
    rates = {}
    for scope, metrics in scores.items():
        old, new = metrics["D2"], metrics["audit"]
        require(all(old[name] == new[name] for name in old if name.startswith("current_"))
                and old["next_memory_valid"] == new["next_memory_valid"], "First task or carried memory changed")
        require(sum(part[scope]["weighted_difference"] for part in parts) == new["next_completed"] - old["next_completed"]
                and sum(part[scope]["arrival"] * (part[scope]["candidate_utility"] - part[scope]["D2_utility"])
                        for part in parts) == new["utility"] - old["utility"], "Trigger decomposition does not reconcile")
        rates[scope] = Fraction(sum(part[scope]["arrival"] for part in parts))
        require(0 <= rates[scope] <= 1, "Trigger prefixes overlap")
    agreement = "hierarchical_did_not_probe_first"
    if trees["D2"][0] == PROBE:
        reference_plan = Planner(contracts["D2"], bridge(scopes["overall"], (study.matrix,))).solve(root)
        agreement = "known_rate_did_not_probe_first"
        if reference_plan.chosen == PROBE:
            expected = dict(reference_plan.continuations[PROBE][1])[0]
            agreement = "equal" if expected == dict(trees["D2"][1])[0] else "different"
    b_given_trigger = b_mass * rates.get("B", 0) / rates["overall"] if rates["overall"] else None
    return {"p_B": b_mass, "public_frame": asdict(root), "scores": scores, "trees": trees, "trigger_prefixes": parts,
            "trigger_probability": rates, "p_B_given_trigger": b_given_trigger, "negative_subtree_comparison": agreement}


def write_lines(path, rows):
    part = path.with_suffix(".part")
    with part.open("wb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", filename="", mtime=0) as stream:
        for row in rows:
            stream.write(canonical(row) + b"\n")
    part.replace(path)


def capture(output, freeze):
    freeze, config = freeze_inputs(freeze)
    studies = Study(config)
    rows = roster(config)
    provenance = {"freeze": freeze, "manifest_sha256": file_sha(MANIFEST), "design_sha256": file_sha(DESIGN)}
    world_dir = output / "checkpoints/worlds"
    history_dir = output / "checkpoints/histories"
    world_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)
    receipt = output / "capture.json"
    if receipt.exists():
        saved = read_json(receipt)
        require(saved["provenance"] == provenance and all(file_sha(output / name) == digest
                for name, digest in saved["artifacts"].items()), "Existing capture differs from the freeze")
        print("Complete sealed cohort is available.")
        return

    began = time.monotonic()
    occurrences = Counter()
    for ordinal, row in enumerate(rows, 1):
        checkpoint = world_dir / f'{row["index"]:04d}.json.gz'
        if checkpoint.exists():
            result = read_json(checkpoint)
            require(result["provenance"] == provenance and result["index"] == row["index"], "Mismatched world checkpoint")
        else:
            world = studies.world(row)
            prefix = collect_prefix(studies, world.acquired(), lambda *args: reveal(world, *args))
            status = classify(prefix, config)
            cut = prefix["tasks"][-1]
            natural = {"local": cut["steps"][-1]["after"] if cut["steps"] else 0, "global": cut["global_after"]}
            result = {"provenance": provenance, "index": row["index"], "status": status, "natural": natural,
                      "history": None, "actual_B": None, "prefix": prefix}
            if status == "eligible":
                mode = prefix["versions"][cut["version_after"]]["mode"]
                root = Frame(0, "N", 5, 10, mode)
                history = sha(canonical(prefix))
                history_path = history_dir / f"{history}.json.gz"
                if not history_path.exists():
                    content = evaluate(studies, root, prefix_events(prefix), config["cut_tick"])
                    write_json(history_path, pack({"provenance": provenance, "id": history, **content}))
                result.update(history=history, actual_B=is_b(STATES[world.states[config["cut_tick"]]], root))
            write_json(checkpoint, result)
        if result["history"] is not None:
            occurrences[result["history"]] += 1
        if ordinal % 100 == 0 or ordinal in (1, len(rows)):
            print(f"{ordinal}/{len(rows)} worlds, {sum(occurrences.values())} eligible, {len(occurrences)} histories, "
                  f"{time.monotonic() - began:.1f}s", flush=True)

    def histories():
        for identity, count in sorted(occurrences.items()):
            row = read_json(history_dir / f"{identity}.json.gz")
            require(row["provenance"] == provenance and row["id"] == identity, "Mismatched history checkpoint")
            yield {**row, "world_occurrences": count}

    world_path, history_path = output / "world-ledger.jsonl.gz", output / "history-ledger.jsonl.gz"
    write_lines(world_path, (read_json(world_dir / f'{row["index"]:04d}.json.gz') for row in rows))
    write_lines(history_path, histories())
    write_json(receipt, {"provenance": provenance, "worlds": len(rows), "eligible": sum(occurrences.values()),
                         "distinct_histories": len(occurrences), "model_requests": 0,
                         "artifacts": {path.name: file_sha(path) for path in (world_path, history_path)}}, pretty=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("manifest", "capture"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--freeze")
    args = parser.parse_args()
    if args.mode == "manifest":
        create_manifest(read_json(DESIGN))
        return
    require(args.out is not None and args.freeze is not None, "Capture requires a freeze and output path")
    with one_writer(args.out):
        capture(args.out, args.freeze)


if __name__ == "__main__":
    main()
