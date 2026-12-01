"""Capture and independently replay the one preregistered offline G4-B cohort."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
import json
from pathlib import Path

from bmm_g3_protocol import ROOT, SOURCES as G3_SOURCES, canonical, file_sha, git, read_json, sha, write_json
from bmm_g3_world import FixedLaw, FixedWorld, episode, replay_policy
from bmm_g4_b_metrics import analyze, measure
from bmm_g4_config import Configuration, DIR, G3_BASE, REGISTRY, historical_integrity
from bmm_g4_trial_policy import make_actor
from bmm_v4_model import OBSERVED, STATES, Observation, PublicTask, plan


B_REGISTRATION = "13f9780747f4099a6ed12db4b24b53a4fa791a27"
SOURCES = (
    REGISTRY, "scripts/bmm_g4_development.py", "scripts/bmm_g4_b_metrics.py",
    "scripts/bmm_g4_trial_policy.py", "scripts/bmm_g4_belief.py", "scripts/bmm_g4_config.py",
    "tests/acceptance/ftmr_v4_g4_b.py", *G3_SOURCES,
)
WITNESSES = (DIR / "g4-a-witnesses.json").relative_to(ROOT).as_posix()
LEDGERS = "ledgers.jsonl.gz"
SCORES = "worlds.jsonl.gz"
SEALED = "capture.json"
RESULTS = "results.json"


def freeze_inputs(commit):
    registered = json.loads(git("show", f"{B_REGISTRATION}:{REGISTRY}"))
    spec = registered["g4_b"]
    commit = git("rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    git("merge-base", "--is-ancestor", B_REGISTRATION, commit)
    git("merge-base", "--is-ancestor", commit, "HEAD")
    witnesses = git("show", f"{spec['a_acceptance_commit']}:{WITNESSES}")
    if (json.loads(witnesses)["decision"] != "G4_A_PASS"
            or (ROOT / WITNESSES).read_bytes().replace(b"\r\n", b"\n") != witnesses):
        raise ValueError("G4-B requires the accepted G4-A witness artifact")
    mapping = {}
    for name in SOURCES:
        raw = git("show", f"{commit}:{name}")
        if (ROOT / name).read_bytes().replace(b"\r\n", b"\n") != raw:
            raise ValueError(f"Source differs from the G4-B freeze: {name}")
        mapping[name] = sha(raw)
    if json.loads(git("show", f"{commit}:{REGISTRY}")) != registered:
        raise ValueError("Frozen registry differs from the preregistration")
    return spec, {"commit": commit, "registration_commit": B_REGISTRATION,
                  "registration_sha256": mapping[REGISTRY], "witness_sha256": sha(witnesses),
                  "sources": mapping}


def methods(spec):
    return tuple(dict.fromkeys((*spec["base_methods"], *spec["ablations"])))


def budgets(spec):
    return (spec["primary_budget"], *spec["sensitivity_budgets"])


def roster(spec):
    return tuple((name, index) for name in spec["condition_order"] for index in range(spec["worlds_per_condition"]))


def world_laws(cfg, spec):
    laws = {}
    for name in spec["condition_order"]:
        row = spec["conditions"][name]
        rule = {"p01": row["rule_p01"], "p10": row["rule_p10"]}
        jam = cfg.fitted_rates["jam"] if row["jam"] == "g3_fit" else row["jam"]
        rates = {"rule": rule, "jam": jam}
        laws[name] = FixedLaw(cfg.emissions, rates), sum(map(F, rule.values()))
    return laws


def world_instance(cfg, spec, laws, condition, index):
    law, kappa = laws[condition]
    namespace = spec["namespace"]
    seed = sha(canonical([namespace, condition, index]))
    world = FixedWorld(law, namespace, spec["condition_order"].index(condition), index, seed, len(cfg.doors))
    return world, kappa, seed


def observation(row):
    return Observation(**{key: value for key, value in row.items() if key != "source"})


def same_prefix(cfg, spec, trace):
    comparisons = ("dynamic", "adaptive", "freeze_weights", "fixed_prior_mean")
    peers = {m: make_actor(cfg, m, spec["duplicate_delivery"]) for m in comparisons}
    counts = {m: {"prefixes": 0, "different_actions": 0, "strict_modeled_gains": 0,
                  "strict_utility_gain_sum": 0.0, "action_pairs": Counter()} for m in comparisons}
    tolerance = spec["attribution"]["utility_tolerance"]
    for task in trace["tasks"]:
        tick = task["tick"]
        for peer in peers.values():
            peer.start(tick)
        mode = trace["versions"][task["initial_version"]]["mode"]
        frame = PublicTask(task["door"], task["allocated"], mode)
        for step in task["steps"]:
            optimal, table = plan(cfg.factory.fitted_model, frame, tuple(step["belief_before"]))
            if optimal != step["action"]:
                raise ValueError("Candidate action differed from its recorded-belief decision")
            for name, peer in peers.items():
                choice = peer.choose(frame)
                delta = table[optimal].utility - table[choice].utility
                record = counts[name]
                record["prefixes"] += 1
                record["action_pairs"][f"{optimal}/{choice}"] += 1
                record["different_actions"] += optimal != choice
                if delta > tolerance:
                    record["strict_modeled_gains"] += 1
                    record["strict_utility_gain_sum"] += delta
            outcome = -1
            if optimal in OBSERVED:
                event = observation(step["observation"])
                outcome = event.result
                for peer in peers.values():
                    peer.observe(event)
            frame = frame.after(optimal, outcome)
        for peer in peers.values():
            peer.close()
    return counts


def telemetry(actor):
    return {"duplicate_ids": actor.duplicate_ids, "rate_history": actor.rate_history}


def grades(cfg, spec, world, kappa, seed, ledger, *, replay):
    expected = {str(b) for b in budgets(spec)}
    if set(ledger["budgets"]) != expected:
        raise ValueError("Wrong budget coverage in G4-B ledger")
    results = {}
    for budget in budgets(spec):
        group = ledger["budgets"][str(budget)]
        if set(group) != set(methods(spec)):
            raise ValueError("Wrong policy coverage in G4-B ledger")
        result = {}
        for method in methods(spec):
            row = group[method]
            trace = row["trace"]
            if trace["method"] != method or trace["budget"] != budget:
                raise ValueError("Wrong budget or method in episode ledger")
            if replay:
                actor = make_actor(cfg, method, spec["duplicate_delivery"])
                replay_policy(trace, actor, cfg.doors)
                if canonical(telemetry(actor)) != canonical(row["telemetry"]):
                    raise ValueError("Rate posterior or evidence duplicate deliveries failed public replay")
            result[method] = measure(world, trace, row["telemetry"]["rate_history"], cfg, float(kappa), spec["calibration"])
        results[str(budget)] = result
    states = tuple(STATES[i] for i in world.states)
    truth = {"kappa": str(kappa),
             "rule_switches": sum(a[0] != b[0] for a, b in zip(states[:-1], states[1:], strict=True)),
             "current_door_faults": sum(state[1 + (door == "E")] for door, state in zip(cfg.doors, states[1:], strict=True))}
    common = same_prefix(cfg, spec, ledger["budgets"][str(spec["primary_budget"])]["hierarchical"]["trace"])
    return {"condition": ledger["condition"], "index": ledger["index"], "seed": seed, "truth": truth,
            "budgets": results, "same_prefix": common}


def capture_world(cfg, spec, world, condition, index):
    records = {}
    for budget in budgets(spec):
        group = {}
        for method in methods(spec):
            actor = make_actor(cfg, method, spec["duplicate_delivery"])
            trace = episode(world, actor, cfg.doors, budget, method)
            group[method] = {"trace": trace, "telemetry": telemetry(actor)}
        records[str(budget)] = group
    return {"condition": condition, "index": index, "budgets": records}


def capture(cfg, spec, frozen, out):
    out.mkdir(parents=True, exist_ok=False)
    laws = world_laws(cfg, spec)
    count = len(roster(spec))
    with ((out / LEDGERS).open("xb") as raw_l, (out / SCORES).open("xb") as raw_s,
          gzip.GzipFile(fileobj=raw_l, mode="wb", filename="", mtime=0, compresslevel=3) as ledger_file,
          gzip.GzipFile(fileobj=raw_s, mode="wb", filename="", mtime=0, compresslevel=3) as score_file):
        for done, (condition, index) in enumerate(roster(spec), 1):
            world, kappa, seed = world_instance(cfg, spec, laws, condition, index)
            ledger = capture_world(cfg, spec, world, condition, index)
            row = grades(cfg, spec, world, kappa, seed, ledger, replay=False)
            raw = canonical(ledger)
            row["ledger_sha256"] = sha(raw)
            ledger_file.write(raw + b"\n")
            score_file.write(canonical(row) + b"\n")
            if done % spec["worlds_per_condition"] == 0:
                print(f"Captured {done}/{count} worlds", flush=True)
    sealed = {"evidence_type": "offline_development", "code_freeze": frozen, "worlds": count,
              "policy_sequences": count * len(budgets(spec)) * len(methods(spec)),
              "artifacts": {path: file_sha(out / path) for path in (LEDGERS, SCORES)}, "model_requests": 0}
    write_json(out / SEALED, sealed, pretty=True)


def audit(cfg, spec, frozen, out):
    sealed = read_json(out / SEALED)
    if (sealed["code_freeze"] != frozen or sealed["worlds"] != len(roster(spec))
            or any(file_sha(out / path) != sealed["artifacts"][path] for path in (LEDGERS, SCORES))):
        raise ValueError("Capture seal does not match cohort, freeze or artifact hashes")
    laws = world_laws(cfg, spec)
    verified = []
    with gzip.open(out / LEDGERS, "rb") as ledgers, gzip.open(out / SCORES, "rb") as scores:
        for (condition, index), raw, expected in zip(roster(spec), ledgers, scores, strict=True):
            ledger = json.loads(raw)
            if (ledger["condition"], ledger["index"]) != (condition, index):
                raise ValueError("Cohort order or world key changed")
            world, kappa, seed = world_instance(cfg, spec, laws, condition, index)
            rebuilt = grades(cfg, spec, world, kappa, seed, ledger, replay=True)
            rebuilt["ledger_sha256"] = sha(raw.rstrip(b"\n"))
            if canonical(rebuilt) != expected.rstrip(b"\n"):
                raise ValueError("Independent public replay or private scoring disagrees")
            verified.append(rebuilt)
            if len(verified) % spec["worlds_per_condition"] == 0:
                print(f"Replayed {len(verified)}/{sealed['worlds']} worlds", flush=True)
    summary = analyze(verified, spec, methods(spec), reproducible=True)
    summary.update(cohort=sealed, g3_base=G3_BASE,
                   verification={"complete_public_replay": True, "matched_world_scores": len(verified),
                                 "unscorable_worlds": 0, "task_exposures": sealed["policy_sequences"] * len(cfg.doors),
                                 "confirmation_worlds": 0})
    write_json(out / RESULTS, summary, pretty=True)
    print(summary["decision_gate"]["decision"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "audit"))
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec, frozen = freeze_inputs(args.freeze)
    historical_integrity()
    cfg = Configuration()
    stage = capture if args.stage == "capture" else audit
    stage(cfg, spec, frozen, args.out.resolve())


if __name__ == "__main__":
    main()
