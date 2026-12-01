"""Sealed W2 input validation, causal public projection and scorer-side joins."""

from dataclasses import asdict
import gzip
import json
from pathlib import Path

from bmm_g3_protocol import ROOT, canonical, file_sha, git, read_json, sha
from bmm_g3_world import FixedWorld, check_belief
from bmm_g4_config import Configuration, DIR
from bmm_g4_development import budgets, freeze_inputs, methods, observation, roster, world_laws
from bmm_g4_trial_policy import make_actor
from bmm_g41_belief import ForwardCursor, ForwardKernel, budget_attribution, latest_attribution, mixture, value_gap
from bmm_v4_model import ACTION_COST, STATES, PublicTask, plan
from bmm_v4_world import score


OUT = ROOT / "projects/bayesian-memory-maze/g4-1"
DEFAULT_LEDGER = ROOT.parent / "ftmr-v4-g4/reports/ftmr-v4-g4/g4-b-v1"
REGISTRY = (OUT / "G4.1-REGISTRY.json").relative_to(ROOT).as_posix()
REGISTERED = "2d0a680890a4bc52a941635c359d5b8e03ae36fc"


def registered_inputs(folder):
    raw = git("show", f"{REGISTERED}:{REGISTRY}")
    if raw != (ROOT / REGISTRY).read_bytes():
        raise ValueError("G4.1 working design differs from its registration")
    study = json.loads(raw)
    git("merge-base", "--is-ancestor", study["g4_execution"], "HEAD")
    prior = study["w2_review_commit"]
    receipt = json.loads(git("show", f"{prior}:context/evidence/FTMR-V4-G4-B.json"))
    if receipt["git_commit"] != study["g4_execution"]:
        raise ValueError("Mismatched verified G4 execution anchor")
    for path, digest in receipt["artifacts"].items():
        if file_sha(ROOT / path) != digest:
            raise ValueError(f"Changed G4 artifact: {path}")
    reviewed = git("show", f"{prior}:projects/bayesian-memory-maze/g4/g4-b-w2-review.json")
    if sha(reviewed) != study["w2_review_json_sha256"]:
        raise ValueError("Prior W2 review hash mismatch")
    b022 = read_json(ROOT / "context/evidence/B022-A-results.json")
    original = read_json(DIR / "g4-b-results.json")
    if (b022["analysis"]["joint_gate"] != study["prior_decisions"]["B022-A"]
            or original["decision_gate"]["decision"] != study["prior_decisions"]["G4-B"]):
        raise ValueError("Historical verdict mismatch")
    seal = read_json(folder / "capture.json")
    if (file_sha(folder / "capture.json") != file_sha(DIR / "g4-b-capture.json")
            or file_sha(folder / "results.json") != file_sha(DIR / "g4-b-results.json")):
        raise ValueError("Original G4-B seal or result mismatch")
    spec, frozen = freeze_inputs(study["g4_freeze"])
    if frozen != seal["code_freeze"]:
        raise ValueError("G4-B original freeze mismatch")
    for path, digest in seal["artifacts"].items():
        if file_sha(folder / path) != digest:
            raise ValueError(f"Changed sealed ledger artifact: {path}")
    return study, spec, seal, json.loads(reviewed)


def sealed_worlds(folder: Path, cfg, spec):
    """Recover original W2 tapes from already sealed keys. No seed draws."""
    law, kappa = world_laws(cfg, spec)["W2"]
    with (gzip.open(folder / "ledgers.jsonl.gz", "rb") as src,
          gzip.open(folder / "worlds.jsonl.gz", "rb") as scored):
        for key, raw, score_line in zip(roster(spec), src, scored, strict=True):
            ledger, graded = json.loads(raw), json.loads(score_line)
            if (any((x["condition"], x["index"]) != key for x in (ledger, graded))
                    or sha(raw.rstrip(b"\n")) != graded["ledger_sha256"]):
                raise ValueError("Sealed world key or canonical ledger hash mismatch")
            condition, index = key
            if condition != "W2":
                continue
            if (graded["seed"] != sha(canonical([spec["namespace"], condition, index]))
                    or graded["truth"]["kappa"] != str(kappa)):
                raise ValueError("Retained world seed or law is inconsistent")
            world = FixedWorld(law, spec["namespace"], spec["condition_order"].index(condition),
                               index, graded["seed"], len(cfg.doors))
            chain = tuple(STATES[i] for i in world.states)
            switches = sum(a[0] != b[0] for a, b in zip(chain[:-1], chain[1:], strict=True))
            faults = sum(s[1 + (d == "E")] for s, d in zip(chain[1:], cfg.doors, strict=True))
            if (switches, faults) != (graded["truth"]["rule_switches"], graded["truth"]["current_door_faults"]):
                raise ValueError("Reconstructed tape does not match the sealed scorer totals")
            yield world, ledger, graded


def public_trace(trace, duplicates):
    """Strip all stored estimator probabilities before building causal prefixes."""
    task_keys = ("tick", "door", "allocated", "global_before", "initial_version", "stop", "final_version", "global_after")
    step_keys = ("index", "room", "before_budget", "version", "action", "legal_actions", "after_budget",
                 "observation", "memory_ids", "revision")
    tasks = []
    for task in trace["tasks"]:
        view = {key: task[key] for key in task_keys}
        view["steps"] = [{key: step[key] for key in step_keys if key in step} for step in task["steps"]]
        tasks.append(view)
    return {"budget": trace["budget"], "acquisition": trace["acquisition"], "stable_notes": trace["stable_notes"],
            "versions": trace["versions"], "tasks": tasks, "duplicate_ids": duplicates}


def at_root(history, prefix):
    """Exact public information at an archived decision; exclude future steps and versions."""
    tick, step = prefix["tick"], prefix["step"]
    task = history["tasks"][tick - 1]
    current = {key: task[key] for key in ("tick", "door", "allocated", "global_before", "initial_version")}
    current["steps"] = task["steps"][:step - 1]
    return {
        "budget": history["budget"], "acquisition": history["acquisition"], "stable_notes": history["stable_notes"],
        "prior_tasks": history["tasks"][:tick - 1], "current_task": current,
        "versions": history["versions"][:prefix["version"] + 1],
        "room": prefix["room"], "global_remaining": prefix["global_remaining"], "frame": prefix["frame"],
        "legal_actions": prefix["legal_actions"],
    }


def steps_for_root(root):
    return (step for task in (*root["prior_tasks"], root["current_task"]) for step in task["steps"])


def events_for_root(root):
    return tuple(observation(step["observation"]) for step in steps_for_root(root) if "observation" in step)


def same_probabilities(a, b):
    check_belief(a, b)


def reconstruct_public(cfg, duplicate, trace, telemetry, kernel, choice_methods, tolerance):
    """Compute every reported decision from the public trace. No evaluator argument."""
    source = trace["method"]
    history = public_trace(trace, telemetry["duplicate_ids"])
    public_methods = tuple(dict.fromkeys((*choice_methods, source)))
    actors = {m: make_actor(cfg, m, duplicate) for m in public_methods}
    estimator = ForwardCursor(kernel, cfg.prior)
    model = cfg.factory.fitted_model
    rows = []
    for task, archived in zip(history["tasks"], trace["tasks"], strict=True):
        tick, remaining = task["tick"], task["global_before"]
        estimator.start(tick)
        for actor in actors.values():
            actor.start(tick)
        same_probabilities(actors[source].belief, archived["belief_at_start"])
        mode = history["versions"][task["initial_version"]]["mode"]
        frame = PublicTask(task["door"], task["allocated"], mode)
        for step, old in zip(task["steps"], archived["steps"], strict=True):
            if frame.budget != step["before_budget"] or tuple(step["legal_actions"]) != frame.legal():
                raise ValueError("Archived public frame cannot be reconstructed")
            before, now = estimator.beliefs()
            h = actors["hierarchical"]
            for independent, original in zip(now.joint, h.tracker.rows, strict=True):
                same_probabilities(independent, original)
            same_probabilities(mixture(tuple(map(float, cfg.prior)), now.conditional), actors["freeze_weights"].belief)
            same_probabilities(actors[source].belief, old["belief_before"])
            choices = {m: plan(model, frame, a.belief) for m, a in actors.items()}
            if choices[source][0] != step["action"]:
                raise ValueError("Recomputed choice disagrees with archived policy")
            full = choices["hierarchical"]
            gap = value_gap(full[1], full[0], choices["freeze_weights"][0])
            factorial = latest_attribution(model, frame, before, now, estimator.latest, full)
            factorial["rate_before_latest"] = before.rate
            rows.append({
                "tick": tick, "step": step["index"], "version": step["version"],
                "room": step["room"], "frame": asdict(frame), "global_remaining": remaining,
                "legal_actions": frame.legal(), "actual_action": step["action"],
                "posterior": now.describe(frame.door, frame.memory_mode),
                "choices": {m: choices[m][0] for m in choice_methods},
                "strict_online_weight_effect": gap > tolerance and full[0] != choices["freeze_weights"][0],
                "freeze_weight_candidate_utility_loss": gap,
                "latest_observation_factorial": factorial,
                "local_budget_diagnostic": budget_attribution(model, frame, h.belief, full[0], remaining),
            })
            event = observation(step["observation"]) if "observation" in step else None
            if event is not None:
                estimator.observe(event)
                for actor in actors.values():
                    actor.observe(event)
            same_probabilities(actors[source].belief, old["belief_after"])
            remaining -= ACTION_COST[step["action"]]
            frame = frame.after(step["action"], -1 if event is None else event.result)
        for actor in actors.values():
            actor.close()
    actor = actors[source]
    if canonical({"duplicate_ids": actor.duplicate_ids, "rate_history": actor.rate_history}) != canonical(telemetry):
        raise ValueError("Archived rate history or duplicate delivery not reproduced")
    return {"method": source, "history": history, "prefixes": rows}


def w2_rates(cfg, spec):
    true = spec["conditions"]["W2"]
    return {"rule": {"p01": true["rule_p01"], "p10": true["rule_p10"]}, "jam": cfg.fitted_rates["jam"]}


def scorer_join(cfg, world, lane, reference_kernel):
    """Join realized labels after choosing from public histories. Reference sees only the law."""
    cursor = ForwardCursor(reference_kernel, (1,))
    rows = iter(lane["prefixes"])
    for task in lane["history"]["tasks"]:
        tick = task["tick"]
        cursor.start(tick)
        for step in task["steps"]:
            row = next(rows)
            if (row["tick"], row["step"]) != (tick, step["index"]):
                raise ValueError("Scorer received a misaligned prefix")
            _, posterior = cursor.beliefs()
            frame = PublicTask(**row["frame"])
            known, values = plan(cfg.factory.fitted_model, frame, posterior.state)
            row["scorer_only"] = {
                "state_Z_JN_JE": STATES[world.states[tick]], "known_rate_state": posterior.state,
                "known_rate_action": known,
                "known_rate_action_utility": {action: value.utility for action, value in values.items()},
            }
            if "observation" in step:
                cursor.observe(observation(step["observation"]))


def original_score_check(cfg, world, trace, sealed):
    independently_rebuilt = score(world, trace, cfg.doors)
    for key in ("completed", "false_revision", "actions", "true_revisions", "first_drift", "repair_delay"):
        if independently_rebuilt[key] != sealed[key]:
            raise ValueError(f"Mismatch in the retained episode score: {key}")


def phase_one_rows(folder, cfg, study, spec):
    option = study["phase_1"]
    likelihood = ForwardKernel(cfg.emissions, tuple(cfg.rates(k) for k in cfg.kappas))
    reference = ForwardKernel(cfg.emissions, (w2_rates(cfg, spec),))
    for world, ledger, scored in sealed_worlds(folder, cfg, spec):
        for budget in budgets(spec):
            for method in methods(spec):
                lane = ledger["budgets"][str(budget)][method]
                pure = reconstruct_public(cfg, spec["duplicate_delivery"], lane["trace"], lane["telemetry"],
                                          likelihood, option["choice_methods"], option["strict_utility_tolerance"])
                original_score_check(cfg, world, lane["trace"], scored["budgets"][str(budget)][method])
                scorer_join(cfg, world, pure, reference)
                pure["world"] = ledger["index"]
                yield world, pure
