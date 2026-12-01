"""Independent unnormalized W2 tree traversal and trigger audit."""

from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction as F

from bmm_ftmr_natural import scored_metrics
from bmm_g21_reference import COST, Frame as Public, actions, advance, closes
from bmm_g5a_model import Frame, PROBE
from bmm_g5a_score import ReferenceScorer, as_frame
from bmm_g5b_audit import require
from bmm_v4_model import STATES
from bmm_w2_risk import is_b, prefix_events
from bmm_w2_risk_stats import audit_posterior, future_mass


EXITS = ("no_probe", "raw_one", "raw_zero_audited_or_changed", "raw_zero_clean")
GATES = ("no_first_failure", "insufficient_funds", "audit_unavailable",
         "chooses_audit", "replaceable_retry", "other_action")


def forward(study, schedule, root, tree, weight, arm, tracked=()):
    engine = ReferenceScorer(study.cfg.emissions, None if arm == "D0" else study.d2,
                             ("N", "E"), 5, (study.matrix,))
    totals, releases, exits, gates = (Counter() for _ in range(4))
    arrivals, earned, nodes = {}, {}, {}

    def walk(task, frame, funds, mass, node, trace, clean=False, active=None):
        total = sum(mass)
        if frame is None or frame.slots == 0:
            require(node is None, "A tree continued past the horizon or exhausted allowance")
            totals["terminal"] += total
            return
        require(node is not None and 0 < frame.slots <= funds, "A live account has no continuation")
        action, children = node
        nodes[trace] = action
        native = (action in actions(frame) if action != PROBE
                  else task == 0 and not frame.cheap_used and arm != "D0")
        require(native, f"Freshness, diagnostic slot, or legal move violated at {trace}: {action}")
        spent = 1 if action == PROBE else COST[action]
        require(spent <= funds and spent <= frame.slots, "Cost exceeds a live balance")
        public = Frame(task, frame.door, frame.slots, funds, frame.mode, frame.cheap_used, frame.report, frame.revised)
        if trace in tracked:
            active = trace
            arrivals[trace] = (public, total)
        if arm == "D2" and clean and trace[-1] == (1, "attempt", 0):
            first = sum(step[:2] == (1, "attempt") for step in trace) == 1
            if first:
                if min(frame.slots, funds) < 4:
                    bucket = "insufficient_funds"
                elif "rule_audit" not in actions(frame):
                    bucket = "audit_unavailable"
                elif action == "attempt":
                    bucket = "replaceable_retry"
                    active = trace
                    arrivals[trace] = (public, total)
                else:
                    bucket = "chooses_audit" if action == "rule_audit" else "other_action"
                gates[bucket] += total
        label = ("current", "next")[task]
        totals[f"{label}_cost"] += total * spent
        totals["cost"] += total * spent
        if action == "rule_audit":
            totals[f"{label}_audit"] += total
        if action == PROBE:
            totals["reference_probe_used"] += total
        if action == "revise":
            false = sum(p for p, state in zip(mass, STATES, strict=True) if state[0] == frame.mode)
            totals[f"{label}_false_revision"] += false
            totals[f"{label}_correct_revision"] += total - false
            if active is not None:
                earned.setdefault(active, Counter())["utility"] -= false / 3
        emissions = engine.likelihood.get((frame.door, frame.mode, action))
        required = {0, 1} if emissions is not None else {-1}
        require(len(children) == len(required) and {reply for reply, _ in children} == required,
                "Tree replies do not match the observation contract")
        left = funds - spent
        for reply, child in children:
            branch = (mass if emissions is None else
                      tuple(p * q for p, q in zip(mass, emissions[reply], strict=True)))
            chance = sum(branch)
            after = (replace(frame, slots=frame.slots - spent, cheap_used=True) if action == PROBE
                     else advance(frame, action, reply))
            require(frame.slots - after.slots == funds - left == spent and 0 <= after.slots <= left,
                    "Local and global debits differ")
            next_trace = (*trace, (task, action, reply))
            if action == "attempt" and reply == 1:
                totals[f"{label}_completed"] += chance
                if active is not None:
                    earned.setdefault(active, Counter()).update(completion=chance, utility=chance)
            if not closes(after, action, reply):
                walk(task, after, left, branch, child, next_trace, clean, active)
            elif task == 1:
                require(child is None, "Action past the second task")
                if arm == "D2" and clean and action == "attempt" and not reply and not after.slots:
                    if not any(step[:2] == (1, "attempt") for step in trace):
                        gates["insufficient_funds"] += chance
                totals["terminal"] += chance
            else:
                local = (min(left, 1 + min(5, (left + 7) // 8))
                         if schedule == "natural_q1" else min(left, 5))
                releases[str(local)] += chance
                predicted = future_mass(study.matrix, branch)
                require(sum(predicted) == chance, "W2 task transition lost mass")
                totals["next_memory_valid"] += sum(p for p, s in zip(predicted, STATES, strict=True)
                                                   if s[0] == after.mode)
                clean_exit = False
                if arm == "D2":
                    probe = [step[2] for step in next_trace if step[1] == PROBE]
                    require(len(probe) <= 1, "Diagnostic slot reused")
                    if not probe:
                        exit_name = "no_probe"
                    elif probe[0] == 1:
                        exit_name = "raw_one"
                    elif after.mode != root.memory or any(step[1] in {"rule_audit", "revise"} for step in next_trace):
                        exit_name = "raw_zero_audited_or_changed"
                    else:
                        exit_name, clean_exit = "raw_zero_clean", True
                    exits[exit_name] += chance
                walk(1, Public("E", local, after.mode), left, predicted, child, next_trace, clean_exit, active)

    walk(0, as_frame(root), root.global_left, weight, tree, ())
    require(totals["terminal"] == sum(releases.values()) == 1, "Forward traversal lost probability")
    if arm == "D2":
        require(sum(exits.values()) == 1 and 1 - exits["no_probe"] == totals["reference_probe_used"],
                "Diagnostic exit partition differs from purchase")
        gates["no_first_failure"] = exits["raw_zero_clean"] - sum(gates.values())
        require(gates["no_first_failure"] >= 0 and
                sum(chance for _, chance in arrivals.values()) == gates["replaceable_retry"], "Invalid gate partition")
    return scored_metrics(totals, root, weight), dict(releases), exits, gates, arrivals, earned, nodes


def fractions(row):
    return {key: F(value) for key, value in row.items()}


def check_splice(old, new, triggers):
    require(all(old[trace] == "attempt" and new.get(trace) == "rule_audit" for trace in triggers),
            "A replaceable retry failed to become a paid audit")
    for trace in old.keys() | new.keys():
        if any(trace[:len(prefix)] == prefix for prefix in triggers):
            continue
        require(trace in old and trace in new and old[trace] == new[trace],
                "The policy tree changed outside a replaceable retry")


def verify_history(study, case, row, design):
    from bmm_ftmr_budget_staircase import ARMS, cell_name, root_for

    prefix, fixed, observed = case
    events = prefix_events(prefix)
    posterior = audit_posterior(study, events)
    mask = tuple(is_b(state, observed) for state in STATES)
    p_b = sum(p for p, take in zip(posterior, mask, strict=True) if take)
    require(p_b == F(row["p_B"]) and row["observed_local"] == observed.local, "Initial B or recorded account differs")
    weights = {"overall": posterior}
    if p_b:
        weights["B"] = tuple(p / p_b if take else F(0) for p, take in zip(posterior, mask, strict=True))
    diagnostics = {}
    for schedule in design["remainders"]:
        for local in design["locals"]:
            cell = cell_name(schedule, local)
            root = root_for(schedule, local, fixed, observed)
            data = row["cells"][cell]
            require(asdict(root) == data["public_frame"] and weights.keys() == data["scores"].keys()
                    and set(data["trees"]) == set(ARMS), "Grid, root, or scopes disagree")
            diagnostics[cell] = {}
            parts = {tuple(map(tuple, part["steps"])): part for part in data["trigger_prefixes"]}
            require(len(parts) == len(data["trigger_prefixes"]), "Trigger ledger contains duplicate traces")
            for scope, weight in weights.items():
                d2 = forward(study, schedule, root, data["trees"]["D2"], weight, "D2")
                exits, gates, arrivals, d2_earned, d2_nodes = d2[2:]
                override = forward(study, schedule, root, data["trees"]["audit"], weight, "audit", tracked=arrivals)
                audit_arrivals, audit_earned, audit_nodes = override[4:]
                d0 = forward(study, schedule, root, data["trees"]["D0"], weight, "D0")
                check_splice(d2_nodes, audit_nodes, arrivals)
                require(arrivals.keys() == parts.keys() and arrivals == audit_arrivals, "Independent trigger set or account differs")
                for arm, result in (("D0", d0), ("D2", d2), ("audit", override)):
                    metrics, releases = result[:2]
                    require(metrics == fractions(data["scores"][scope][arm])
                            and releases == fractions(data["next_local_release"][scope][arm]),
                            f"Forward exact scores differ for {row['id']}/{cell}/{scope}/{arm}")
                require(d2[1] == override[1], "Task-5 release changed under the override")
                realized_completion, realized_utility = F(0), F(0)
                for trace, (frame, mass) in arrivals.items():
                    ledger = fractions(parts[trace][scope])
                    require(mass == ledger["arrival"] and asdict(frame) == parts[trace]["frame"],
                            "Trigger prefix probability or frame differs")
                    old = d2_earned.get(trace, Counter())
                    new = audit_earned.get(trace, Counter())
                    complete_delta = new["completion"] - old["completion"]
                    realized_completion += complete_delta
                    realized_utility += new["utility"] - old["utility"]
                    require(old["completion"] == ledger["D2_next_completed"] * mass
                            and new["completion"] == ledger["candidate_next_completed"] * mass
                            and complete_delta == ledger["conditional_difference"] * mass == ledger["weighted_difference"]
                            and old["utility"] == ledger["D2_utility"] * mass
                            and new["utility"] == ledger["candidate_utility"] * mass,
                            "Forward trigger continuation differs")
                before, after = d2[0], override[0]
                require(gates["replaceable_retry"] == F(data["trigger_probability"][scope])
                        and realized_completion == after["next_completed"] - before["next_completed"]
                        and realized_utility == after["utility"] - before["utility"],
                        "Trigger contributions fail to reconcile")
                diagnostics[cell][scope] = {key: F(exits[key]) for key in EXITS} | {
                    key: F(gates[key]) for key in GATES}
    return diagnostics
