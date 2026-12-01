"""Re-plan the archived W2 cohort with its actual balances."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction as F
import json
from pathlib import Path

import bmm_g5a_plan
import bmm_w2_risk as w2
import bmm_w2_risk_stats as old_stats
from bmm_ftmr_planner import release
from bmm_g3_protocol import canonical, file_sha, git, one_writer, read_json, write_json
from bmm_g5a_model import COST, METRICS, OBSERVATIONS, Frame, Contract, bridge, closes
from bmm_g5a_plan import Planner
from bmm_g5a_score import ReferenceScorer, as_frame, choose_score
from bmm_g5b_audit import AUDIT, hierarchy_at_root, pack, prefix_contribution, require, splice_audit
from bmm_v4_model import STATES


BASE = "f062f71729f86dd6f443f985929d2723fd5ce28b"
W2_FREEZE = "3e4f2ed5d90d65f9fa7af4342dde6333c8b88b05"
DIR = w2.PAPER / "natural-api"
ARCHIVE = w2.DIRECTORY / "results"
NEXT_TASKS = 8
FROZEN = (DIR / "PROTOCOL-A.md", DIR / "PROTOCOL-B.md", DIR / "preflight-a.json",
          w2.ROOT / "scripts/bmm_ftmr_natural.py", w2.ROOT / "scripts/bmm_ftmr_natural_stats.py")


class NaturalContract(Contract):
    def opens_next(self, after):
        limit = release(after.global_left, NEXT_TASKS, 1)
        return replace(super().opens_next(after), local=limit)


def independent_allowance(funds):
    return min(funds, 1 + min(5, (funds + 7) // 8))


class NaturalReference(ReferenceScorer):
    def _step(self, task, frame, funds, action, outcome, rows):
        following, gains = super()._step(task, frame, funds, action, outcome, rows)
        if following is not None and following[0] != task:
            tick, state, left, posterior = following
            following = tick, replace(state, slots=independent_allowance(left)), left, posterior
        return following, gains


def inputs():
    git("merge-base", "--is-ancestor", BASE, "HEAD")
    _, config = w2.freeze_inputs(W2_FREEZE)
    evidence = read_json(w2.ROOT / "context/evidence/FTMR-W2-RISK.json")
    for name, digest in evidence["artifacts"].items():
        require(file_sha(w2.ROOT / name) == digest, f"Archived input changed: {name}")
    _, worlds, histories = old_stats.load(ARCHIVE, W2_FREEZE)
    cases = {}
    for world in worlds:
        h = world["history"]
        if h is None:
            continue
        key = histories[h]
        prefix, natural = world["prefix"], world["natural"]
        cut, = prefix["tasks"][-1]["steps"]
        frame = Frame(**key["public_frame"])
        require(w2.classify(prefix, config) == "eligible"
                and natural == {"local": cut["after"], "global": cut["global_after"]}
                and frame.memory == cut["observation"]["memory_mode"]
                and h == w2.sha(canonical(prefix)), "Cutoff disagrees with archived public account")
        case = (prefix, frame, replace(frame, local=natural["local"], global_left=natural["global"]))
        require(cases.setdefault(h, case) == case, "Repeated public history has a different account")
    require(len(worlds) == 1200 and sum(bool(row["history"]) for row in worlds) == 313
            and len(cases) == 72 and sum(row["actual_B"] is True for row in worlds) == 82,
            "Archived cohort membership changed")
    return config, worlds, histories, cases


def freeze_inputs(ref):
    commit = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    git("merge-base", "--is-ancestor", commit, "HEAD")
    for path in FROZEN:
        at_freeze = git("show", f"{commit}:{path.relative_to(w2.ROOT).as_posix()}")
        require(at_freeze == path.read_bytes().replace(b"\r\n", b"\n"), f"Changed A freeze input: {path}")
    require(read_json(DIR / "preflight-a.json")["status"] == "verified", "Baseline regression missing")
    return commit


def baseline():
    config, worlds, histories, cases = inputs()
    study = w2.Study(config)
    for number, (identity, (prefix, root, _)) in enumerate(cases.items(), 1):
        regenerated = json.loads(canonical(pack(w2.evaluate(study, root, w2.prefix_events(prefix), 4))))
        require(all(value == histories[identity][name] for name, value in regenerated.items()),
                f"Sealed 5/10 tree or metric differs for {identity}")
        if number % 12 == 0:
            print(f"Fixed 5/10 reproduced: {number}/{len(cases)} histories", flush=True)
    frozen = read_json(ARCHIVE / "summary.json")
    recomputed = old_stats.analyze(worlds, histories, config["statistics"])
    require(all(frozen[name] == val for name, val in recomputed.items()), "5/10 summary differs")
    return {"status": "verified", "parent": BASE, "parent_freeze": W2_FREEZE, "worlds": len(worlds),
            "eligible": 313, "histories": len(histories), "exact_trees": 3 * len(histories),
            "fixed_summary_sha256": file_sha(ARCHIVE / "summary.json"), "model_requests": 0}


def scored_metrics(counts, root, row):
    values = tuple(F(counts[key]) for key in METRICS)
    scores = dict(zip(METRICS, values, strict=True))
    scores["utility"], scores["completed_tasks"], _ = choose_score(values)
    scores["current_initial_stale"] = sum(p for s, p in zip(STATES, row, strict=True) if s[0] != root.memory)
    scores["next_initial_stale"] = 1 - scores["next_memory_valid"]
    for task in ("current", "next"):
        for metric in ("audit", "cost"):
            scores[f"{task}_{metric}"] = F(counts[f"{task}_{metric}"])
        scores[f"{task}_missed_revision"] = scores[f"{task}_initial_stale"] - scores[f"{task}_correct_revision"]
        require(0 <= scores[f"{task}_missed_revision"] <= 1, "Invalid missed-revision probability")
    require(scores["current_cost"] + scores["next_cost"] == scores["cost"], "Costs do not sum")
    return scores


def normalized_score(reference, root, row, tree):
    counts = Counter()
    next_release = Counter()

    def walk(runtime, node, mass):
        if runtime is None or not runtime[1].slots:
            require(node is None, "Tree extends a finished task stream")
            counts["terminal_mass"] += mass
            return
        task, frame, funds, posterior = runtime
        require(node is not None, "Tree left a live branch unhandled")
        action, branches = node
        name = ("current", "next")[task]
        if action == AUDIT:
            counts[f"{name}_audit"] += mass
        cost = COST[action]
        counts[f"{name}_cost"] += cost * mass
        replies = dict(branches)
        for reply, p, conditioned in reference._weighted_responses(frame, posterior, action):
            following, gains = reference._step(task, frame, funds, action, reply, conditioned)
            chance = mass * p
            for metric, value in zip(METRICS, gains, strict=True):
                counts[metric] += chance * value
            if following is not None:
                require(following[2] == funds - cost, "A paid action did not debit the global account")
                if following[0] != task:
                    next_release[following[1].slots] += chance
                else:
                    require(following[1].slots == frame.slots - cost, "Wrong local debit")
            walk(following, replies[reply], chance)

    walk((0, as_frame(root), root.global_left, (row,)), tree, F(1))
    require(counts["terminal_mass"] == sum(next_release.values()) == 1, "Probability mass escaped the two tasks")
    scores = scored_metrics(counts, root, row)
    require(tuple(scores[key] for key in METRICS) == reference.read_tree(root, (row,), tree),
            "Independent normalized recurrence disagrees with recorded metrics")
    return scores, dict(next_release)


def trace_key(part):
    return tuple(tuple(event) for event in part["steps"])


def removal_reason(root, contract, tree, steps):
    frame, node = root, tree
    for tick, action, response in steps:
        if node is None or tick != frame.task:
            return "earlier_termination_or_boundary"
        if action not in contract.legal(frame):
            return "earlier_action_unaffordable_or_illegal"
        if node[0] != action:
            return "earlier_D2_action_changed"
        node = dict(node[1])[response]
        frame = contract.after(frame, action, response)
        if not frame.task and closes(frame, action, response):
            frame = contract.opens_next(frame)
    if node is None or not frame.task:
        return "earlier_termination_or_boundary"
    if node[0] == AUDIT:
        return "D2_already_audits"
    if node[0] != "attempt":
        return "D2_chooses_another_action"
    require(not w2.triggers(root, frame, steps, node[0], contract.legal(frame)), "Lost a trigger with identical permissions")
    return "trigger_no_longer_feasible"


def trigger_shift(root, contract, tree, fixed, parts, scopes):
    before = {trace_key(part): part for part in fixed["trigger_prefixes"]}
    after = {trace_key(part): part for part in parts}
    reasons = Counter()
    contributions = {scope: Counter() for scope in scopes}
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key), after.get(key)
        if new is None:
            kind = removal_reason(root, contract, tree, key)
        else:
            kind = "added" if old is None else "retained"
        reasons[kind] += 1
        for scope in scopes:
            if old is not None and new is not None:
                require(F(old[scope]["arrival"]) == F(new[scope]["arrival"]), "Retained public path changed reach probability")
            contributions[scope][kind] += (F(new[scope]["weighted_difference"]) if new else 0) - (
                F(old[scope]["weighted_difference"]) if old else 0)
    return {"path_counts": dict(reasons), "contributions": {name: dict(parts) for name, parts in contributions.items()}}


def evaluate(study, prefix, root, fixed):
    events = w2.prefix_events(prefix)
    joint, matrices = hierarchy_at_root(study.cfg, events, 4)
    doors = ("N", "E")
    pair = bridge(joint, matrices)
    trees, contracts, references = {}, {}, {}
    posterior = old_stats.audit_posterior(study, events)
    in_b = tuple(w2.is_b(s, root) for s in STATES)
    mass_b = sum(p for p, belongs in zip(posterior, in_b, strict=True) if belongs)
    require(mass_b == F(fixed["p_B"]), "Changing the budget changed the fixed W2 B posterior")
    scopes = {"overall": posterior}
    if mass_b:
        scopes["B"] = tuple(p / mass_b if belongs else F(0)
                            for p, belongs in zip(posterior, in_b, strict=True))
    for arm, signal in (("D0", None), ("D2", study.d2)):
        contract = contracts[arm] = NaturalContract(study.cfg.emissions, signal, doors, 5)
        planner = Planner(contract, pair)
        choice = planner.solve(root)
        trees[arm] = choice.continuations[choice.chosen]
        policy_reference = NaturalReference(study.cfg.emissions, signal, doors, 5, matrices)
        require(policy_reference.read_tree(root, joint, trees[arm]) == choice.values[choice.chosen],
                "Natural tree differs from normalized policy score")
        references[arm] = NaturalReference(study.cfg.emissions, signal, doors, 5, (study.matrix,))
    trees["audit"] = splice_audit(planner, root, trees["D2"])
    edits = w2.independent_splice(policy_reference, root, joint, trees["D2"], trees["audit"])
    parts = [{"steps": trace, "frame": asdict(edit[0]),
              **{scope: prefix_contribution(references["D2"], root, (row,), trace, edit) for scope, row in scopes.items()}}
             for trace, edit in edits.items()]
    scores, releases, trigger = {}, {}, {}
    shifts = trigger_shift(root, contracts["D2"], trees["D2"], fixed, parts, scopes)
    for scope, row in scopes.items():
        scores[scope], releases[scope] = {}, {}
        for arm in w2.ARMS:
            base = "D0" if arm == "D0" else "D2"
            scores[scope][arm], releases[scope][arm] = normalized_score(references[base], root, row, trees[arm])
        new, raw = scores[scope]["audit"], scores[scope]["D2"]
        increase = new["next_completed"] - raw["next_completed"]
        require(all(new[k] == raw[k] for k in raw if k.startswith("current_") or k == "next_memory_valid"),
                "Override changed the previous task or carried version")
        require(sum(part[scope]["weighted_difference"] for part in parts) == increase
                and sum(shifts["contributions"][scope].values()) ==
                increase - old_stats.change(fixed, scope, "audit", "D2"), "Budget change does not reconcile with trigger paths")
        trigger[scope] = F(sum(part[scope]["arrival"] for part in parts))
    return {"public_frame": asdict(root), "p_B": mass_b, "trees": trees, "scores": scores,
            "next_local_release": releases, "trigger_prefixes": parts, "trigger_probability": trigger,
            "trigger_shift": shifts}


def capture(output, freeze):
    config, worlds, histories, cases = inputs()
    study = w2.Study(config)
    size = max(root.global_left for _, _, root in cases.values()) + 1
    # Identical integer recurrence with enough exponents for the recorded global account.
    table = bmm_g5a_plan.POWERS
    bmm_g5a_plan.POWERS = table + tuple(100 ** i for i in range(len(table), size))
    provenance = {"freeze": freeze, "parent_freeze": W2_FREEZE, "parent": BASE,
                  "fixed_history_sha256": file_sha(ARCHIVE / "history-ledger.jsonl.gz")}
    checkpoint = output / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    result = []
    for number, (identity, (prefix, _, root)) in enumerate(cases.items(), 1):
        path = checkpoint / f"{identity}.json"
        if path.exists():
            row = read_json(path)
            require(row["provenance"] == provenance and row["id"] == identity, "Incompatible natural-budget checkpoint")
        else:
            row = pack({"id": identity, "world_occurrences": histories[identity]["world_occurrences"],
                        "provenance": provenance, **evaluate(study, prefix, root, histories[identity])})
            write_json(path, row)
        result.append(row)
        if number % 12 == 0:
            print(f"Natural budgets planned: {number}/{len(cases)} histories", flush=True)
    w2.write_lines(output / "natural-trees.jsonl.gz", result)
    w2.write_lines(output / "world-join.jsonl.gz", (
        {name: world[name] for name in ("index", "status", "history", "actual_B", "natural")} for world in worlds))
    return {"provenance": provenance, "worlds": 1200, "eligible": 313, "distinct_histories": len(result),
            "new_worlds": 0, "model_requests": 0, "artifacts": {
                name: file_sha(output / name) for name in ("natural-trees.jsonl.gz", "world-join.jsonl.gz")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "capture"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze")
    args = parser.parse_args()
    if args.mode == "baseline":
        write_json(args.out, baseline(), pretty=True)
    else:
        freeze = freeze_inputs(args.freeze)
        with one_writer(args.out):
            require(not (args.out / "capture.json").exists(), "The fixed A capture already finished")
            write_json(args.out / "capture.json", capture(args.out, freeze), pretty=True)


if __name__ == "__main__":
    main()
