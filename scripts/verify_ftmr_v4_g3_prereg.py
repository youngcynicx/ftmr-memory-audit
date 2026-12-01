"""Audit the frozen G3 design and recompute its analytic sample size without executing any arm."""

from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import ceil, log, prod
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = "projects/bayesian-memory-maze/specs/ftmr-v4-g3-prereg.json"
ENDPOINTS = ("completion", "safety")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def frozen_sources(history):
    paths = (history["g2_design"], "scripts/bmm_v4_model.py", "scripts/bmm_v4_world.py",
             "context/evidence/B022-A-results.json", "context/evidence/FTMR-V4-G1-G2.json",
             "context/evidence/FTMR-V4-G2-1.json")
    blobs = {path: subprocess.check_output(["git", "show", f"{history['base_commit']}:{path}"], cwd=ROOT) for path in paths}
    for path, original in blobs.items():
        require((ROOT / path).read_bytes().replace(b"\r\n", b"\n") == original, f"Historical source changed: {path}")
    g2_spec = json.loads(blobs[history["g2_design"]])
    formal = blobs["context/evidence/B022-A-results.json"]
    g2 = json.loads(blobs["context/evidence/FTMR-V4-G1-G2.json"])
    g21 = json.loads(blobs["context/evidence/FTMR-V4-G2-1.json"])
    require(json.loads(formal)["analysis"]["joint_gate"] == history["b022_a_gate"] == "FAIL", "Lost original B022-A FAIL")
    require(g2["research_decision"] == g21["original_g2_decision"] == history["g2_decision"] == "CONDITIONAL_MECHANISM_NO_GO",
            "Lost original G2 NO-GO")
    require(digest(formal) == g21["B022-A"]["result_blob_sha256"], "Wrong B022-A result blob")
    return g2_spec, {path: digest(raw) for path, raw in blobs.items()}


def split_checks(world, old):
    order = ("fit", "selection", "confirmation")
    require(world["phase_order"] == list(order) and world["stratum_order"] == ["rule_kappa", "jam_kappa"], "Changed phase or stratum order")
    splits = world["splits"]
    require(set(splits) == set(order) and len({s["namespace"] for s in splits.values()}) == 3, "Split namespaces overlap")
    for axis, old_levels in (
        ("rule_kappa", {F(p["rule_enter"] + p["rule_revert"], 100) for p in old["profiles_percent"].values()}),
        ("jam_kappa", {F(p["jam_enter"] + 100 - p["jam_stay"], 100) for p in old["profiles_percent"].values()}),
    ):
        fit, select, confirm = ([F(value) for value in splits[name][axis]] for name in order)
        require(all(len(x) == 2 and 0 < x[0] < x[1] < 1 for x in (fit, select, confirm)), f"Invalid {axis} order")
        require(confirm[0] < fit[0] < select[0] < select[1] < fit[1] < confirm[1] and not set(confirm) & old_levels,
                f"{axis} must extrapolate on both sides and use unseen levels")
    pi_rule, pi_jam = (F(world["stationary_on_probability"][k]) for k in ("rule", "jam"))
    require(0 < pi_rule < 1 and 0 < pi_jam < 1, "Invalid stationary probabilities")

    def transition(kappa, pi):
        enter, leave = F(kappa) * pi, F(kappa) * (1 - pi)
        require(0 < enter < 1 and 0 < leave < 1 and enter / (enter + leave) == pi, "Wrong stationary probability")
        return {"p01": str(enter), "p10": str(leave)}

    report = {}
    for name in order:
        split = splits[name]
        cells = [{"id": i, "rule_kappa": rule, "jam_kappa": jam,
                  "rule_transition": transition(rule, pi_rule), "jam_transition": transition(jam, pi_jam)}
                 for i, (rule, jam) in enumerate(product(split["rule_kappa"], split["jam_kappa"]))]
        require(len(cells) * F(world["stratum_weights"]) == 1 and split["worlds_per_stratum"] > 0, "Invalid stratum weights or count")
        report[name] = {"namespace": split["namespace"], "worlds_per_stratum": split["worlds_per_stratum"],
                        "planned_worlds": len(cells) * split["worlds_per_stratum"], "strata": cells}
    require(world["world_keys"]["world_seed_bits"] == 256 and report["fit"]["planned_worlds"] == 256
            and report["selection"]["planned_worlds"] == 256, "Changed training sizes or seed commitments")
    return report


def calibration_checks(spec, worlds):
    setup = spec["calibration"]["selection"]
    arms = spec["arms"]
    require(set(arms) == {"dynamic", "multiscale", "adaptive"}, "Missing strong comparator")
    require(set(spec["information"]["common_inputs"]).isdisjoint(spec["information"]["evaluator_only_at_confirmation"]), "Information overlap")
    require(setup["passes_over_selection_per_candidate"] == 1 and not setup["retrain_after_selection"] and not setup["test_retuning"],
            "Selection budget increased")
    count, tasks = setup["candidates_per_arm"], spec["analysis"]["tasks_per_world"]
    for name, arm in arms.items():
        axes = arm["knobs"]
        require(len(axes) == len(set(axes)) and set(axes) == set(arm["grid"]), f"Invalid candidate axes: {name}")
        values = [[F(v) for v in arm["grid"][k]] for k in axes]
        require(all(grid == sorted(set(grid)) for grid in values) and prod(map(len, values)) == count == 16,
                f"Invalid or unequal candidate budget: {name}")
    for name in ("multiscale", "adaptive"):
        grid = arms[name]["grid"]
        require(0 < min(map(F, grid["fast"])) < max(map(F, grid["fast"])) < min(map(F, grid["slow"]))
                < max(map(F, grid["slow"])) < 1, f"Time scales overlap: {name}")
    return {"planned_fit_worlds_shared": worlds["fit"]["planned_worlds"], "planned_selection_worlds_shared": worlds["selection"]["planned_worlds"],
            "candidates_per_arm": count, "candidate_world_evaluations_per_arm": count * worlds["selection"]["planned_worlds"],
            "scored_validation_labels_per_arm": count * worlds["selection"]["planned_worlds"] * tasks}


def inverse_factor(endpoint, assumption):
    margin, bet = F(endpoint["margin"]), F(endpoint["bet_fraction"])
    gap = F(assumption["mean_minus_margin_at_least"])
    second = F(assumption["mean_squared_distance_from_margin_at_most"])
    floor = 1 - bet * (1 + abs(margin))
    require(-1 < margin < 1 and 0 < bet < F(1, 2) and floor > 0 and gap > 0 and second >= gap**2, "Invalid endpoint assumptions")
    return 1 - bet * gap + bet**2 * second / floor


def minimum_size(factor, threshold):
    require(0 < factor < 1, "No finite analytic sample size under these assumptions")
    n = ceil(log(float(threshold)) / log(float(factor)))
    while factor**n > threshold:
        n += 1
    while n > 1 and factor**(n - 1) <= threshold:
        n -= 1
    return n


def power_checks(analysis, design, confirm):
    alpha = F(analysis["per_component_alpha"])
    comparators = analysis["comparators"]
    require(alpha == F(1, 40) and comparators == ["multiscale", "adaptive"] and analysis["focal"] == "dynamic",
            "Wrong conjunction or alpha")
    require(F(analysis["completion"]["margin"]) == F(1, 50) and F(analysis["safety"]["margin"]) == -F(1, 100),
            "Wrong practical or safety margin")
    beta = (1 - F(design["target_joint"])) / (len(comparators) * len(ENDPOINTS))
    require(0 < beta < 1, "Invalid planned power")
    factors = {k: inverse_factor(analysis[k], design[k]) for k in ENDPOINTS}
    minima = {k: minimum_size(c, alpha * beta) for k, c in factors.items()}
    strata = len(confirm["strata"])
    per_stratum_min = (max(minima.values()) + strata - 1) // strata
    per_stratum = 2 ** (per_stratum_min - 1).bit_length()
    n = per_stratum * strata
    require(n == analysis["total_confirm_worlds"] == confirm["planned_worlds"] and per_stratum == confirm["worlds_per_stratum"],
            "Registered N differs from design calculation")

    def evaluate(components):
        failure = {k: min(F(1), v**n / alpha) for k, v in components.items()}
        joint = max(F(0), 1 - len(comparators) * sum(failure.values()))
        return {"component_failure_upper": {k: float(v) for k, v in failure.items()}, "joint_power_lower": float(joint)}

    sensitivity = {}
    for scenario in design["sensitivity"]:
        endpoint = scenario["endpoint"]
        revised = {**design[endpoint], **{k: v for k, v in scenario.items() if k in design[endpoint]}}
        alt = {**factors, endpoint: inverse_factor(analysis[endpoint], revised)}
        sensitivity[scenario["id"]] = evaluate(alt)
    return {"marginal_beta_target": str(beta), "inverse_moment_factors": {k: str(v) for k, v in factors.items()},
            "minimum_n_by_endpoint": minima, "before_power_of_two_rounding_per_stratum": per_stratum_min,
            "registered_n": n, "registered_n_per_stratum": per_stratum, "design_bounds": evaluate(factors), "sensitivity": sensitivity}


def audit():
    raw = (ROOT / REGISTRATION).read_bytes().replace(b"\r\n", b"\n")
    spec = json.loads(raw)
    require(spec["status"] == "PREREGISTERED_NOT_RUN" and spec["history"]["prior_worlds_in_g3"] == 0,
            "Scope is preregistration only")
    require(set(spec["execution_at_registration"]) == {"worlds_generated", "training_runs", "tuning_runs", "confirmation_batches", "real_model_requests"}
            and not any(spec["execution_at_registration"].values()), "Nonzero execution registered")
    old, hashes = frozen_sources(spec["history"])
    world, planner, analysis = (spec[k] for k in ("world", "planner", "analysis"))
    expected = old["profiles_percent"][world["emission_source"]]
    require(world["task_doors"] == old["task_doors"] and len(world["task_doors"]) == analysis["tasks_per_world"] == 12
            and world["registered_budget"] == old["total_budgets"]["mid"] and world["local_cap"] == 5, "Changed G2 world or budget")
    require({k: expected[k] for k in ("attempt_success", "lock_sensitivity", "lock_false_alarm", "audit_accuracy")} == world["emissions_percent"]
            and world["emission_source"] == "joint", "Changed observation law")
    require(planner["action_costs"] == old["actions"] and planner["action_order"] == list(old["actions"])
            and planner["historical_symbol"] == "scripts/bmm_v4_model.py:plan" and planner["tie_round_digits"] == 12
            and planner["horizon_tasks"] == 1 and F(planner["false_revision_weight"]) == F(1, 3),
            "Changed decision contract")
    require(analysis["independent_unit"] == "world" and analysis["no_adaptive_N"] and analysis["no_interim_outcome_access"], "Invalid analysis unit or stopping")
    splits = split_checks(world, old)
    return {"status": "PASS_PREREG_ONLY", "registration": REGISTRATION, "registration_sha256_lf": digest(raw),
            "base_commit": spec["history"]["base_commit"], "historical_source_sha256": hashes,
            "historical_decisions": {"g2": spec["history"]["g2_decision"], "B022-A": spec["history"]["b022_a_gate"]},
            "execution_at_registration": spec["execution_at_registration"], "splits": splits,
            "calibration_budget": calibration_checks(spec, splits), "power": power_checks(analysis, spec["power"], splits["confirmation"])}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
