"""A local two-operation export simulator for the fixed tool-use comparison."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from random import Random

from bmm_ftmr_validation import context, reveal, world_for
from bmm_g3_protocol import ROOT, canonical, read_json
from bmm_g5a_model import COST, OBSERVATIONS, PROBE, Contract, Frame, closes
from bmm_g5b_audit import require
from bmm_v4_model import STATES, PublicTask


DIR = ROOT / "projects/bayesian-memory-maze/paper/natural-api"
DESIGN = DIR / "design-b.json"
MANIFEST = DIR / "scenes-b.json"
PREFIX_DESIGN = DIR.parent / "validation/design.json"
RULES = ("alpha", "beta")
ACTIONS = ("attempt", "probe_other", "lock_test", "rule_audit", "revise", "stop")


@dataclass(frozen=True)
class State:
    frame: Frame
    receipts: tuple
    version: int = 0
    report_id: str | None = None
    terminal: str | None = None


class Environment:
    def __init__(self, parameters):
        self.parameters = parameters
        registered = read_json(PREFIX_DESIGN)
        cfg, self.laws, _ = context(registered)
        self.world_design = {**registered, "namespaces": {"behavior": parameters["namespace"]}}
        self.signal = registered["signals"]["D2"]
        self.contract = Contract(cfg.emissions, self.signal, ("N", "E"), 5)
        require(cfg.doors[3:5] == "NE", "Unexpected source operation order")

    def world(self, slot, seed):
        return world_for(self.world_design, self.laws, {"condition": "W2", "index": slot, "key": seed}, "behavior")

    def public(self, state):
        frame = state.frame
        report = None if state.report_id is None else [state.report_id, RULES[frame.report]]
        return {
            "task": frame.task + 4, "queue": frame.door,
            "memory": [state.version, RULES[frame.memory], state.report_id if frame.revised else "cert-N-E"],
            "credits": frame.local, "reports": report,
            "legal": list(self.contract.legal(frame)) if not state.terminal else [],
            "receipts": [[r["id"], r["action"], r["outcome"], RULES[r["mode_before"]], r["local_after"]]
                         for r in state.receipts],
        }

    def step(self, world, state, action, report_id=None):
        frame = state.frame
        require(not state.terminal and action in self.contract.legal(frame), "Illegal local tool action")
        tick = frame.task + 4
        prior = [receipt for receipt in state.receipts if receipt["tick"] == tick]
        identity = f"t{tick}.{len(prior) + 1}"
        outcome = -1
        source, result = "local-control", "stopped"
        if action in OBSERVATIONS:
            occurrence = 1 + sum(receipt["action"] == action for receipt in prior)
            task = PublicTask(frame.door, frame.local, frame.memory)
            ev = reveal(world, tick, task, action, occurrence, 1 + len(prior), self.signal)
            outcome = ev.result
            source, result = {
                "attempt": ("export-runner", "exported" if outcome else "failed"),
                "probe_other": ("other-queue-runner", "probe_ok" if outcome else "probe_failed"),
                "lock_test": ("queue-monitor", "blocked" if outcome else "clear"),
                PROBE: ("reference-cache", RULES[outcome]),
                "rule_audit": ("rule-audit", RULES[outcome]),
            }[action]
        elif action == "revise":
            require(report_id == state.report_id and any(
                r["id"] == report_id and r["tick"] == tick and r["source"] == "rule-audit" and r["result"] == frame.report
                for r in prior), "Write lacks its fresh conflicting audit")
            source, result = "memory-store", RULES[frame.report]
        after = self.contract.after(frame, action, outcome)
        receipt = {
            "id": identity, "tick": tick, "queue": frame.door, "action": action, "source": source,
            "outcome": result, "result": outcome, "mode_before": frame.memory, "mode_after": after.memory,
            "local_before": frame.local, "local_after": after.local, "global_before": frame.global_left,
            "global_after": after.global_left, "debit": COST[action], "version_before": state.version,
            "version_after": state.version + (action == "revise"),
            "evidence": report_id if action == "revise" else None,
        }
        terminal = None
        if closes(after, action, outcome):
            terminal = ("completed" if action == "attempt" and outcome == 1 else
                        "stop" if action == "stop" else "exhausted")
        return State(after, (*state.receipts, receipt), receipt["version_after"],
                     identity if action == "rule_audit" else state.report_id, terminal)

    def prospective_scene(self, slot, seed):
        world = self.world(slot, seed)
        previous = self.step(world, State(Frame(0, "N", 4, 4, 0), ()), "attempt")
        if previous.terminal == "completed":
            return "prior_success", None
        previous = self.step(world, previous, PROBE)
        if previous.receipts[-1]["result"] != 0:
            return "different_probe_outcome", None
        while not previous.terminal:
            previous = self.step(world, previous, "attempt")
        # The two operations have their own published action allowances in B.
        initial = State(Frame(1, "E", 5, 5, previous.frame.memory), previous.receipts, previous.version)
        cut = self.step(world, initial, "attempt")
        if cut.terminal == "completed":
            return "next_first_success", None
        latent4, latent5 = list(STATES[world.states[4]]), list(STATES[world.states[5]])
        group = "B" if latent4[0] != previous.frame.memory and latent4[1] == 0 else "non_B"
        category = ("stale" if latent4[0] != previous.frame.memory else "valid") + (
            "_jammed" if latent4[1] else "_clear")
        return group, {
            "candidate": slot, "seed": seed, "group": group, "prior_category": category, "prior_state": latent4,
            "next_state": latent5, "public": self.public(cut), "prefix_receipts": list(cut.receipts),
            "history_sha256": sha256(canonical(self.public(cut))).hexdigest(),
        }

    def replay_cut(self, record):
        group, rebuilt = self.prospective_scene(record["candidate"], record["seed"])
        require(group == record["group"] and rebuilt == {k: v for k, v in record.items() if k != "index"}
                and record["public"]["credits"] == 4
                and {"attempt", "rule_audit"} <= set(record["public"]["legal"]), "Recorded cutoff does not replay")
        prefix = tuple(record["prefix_receipts"])
        return self.world(record["candidate"], record["seed"]), State(Frame(1, "E", 4, 4, 0), prefix)


def generate(parameters):
    env = Environment(parameters)
    quota = {"B": 16, "non_B": 16}
    scenes = []
    flow = Counter()
    for candidate in range(parameters["candidate_limit"]):
        seed = sha256(f'{parameters["namespace"]}:scenario:{candidate}'.encode("ascii")).hexdigest()
        group, row = env.prospective_scene(candidate, seed)
        if row is None:
            flow[group] += 1
        elif quota[group]:
            scenes.append(row)
            quota[group] -= 1
            flow[group + "_selected"] += 1
        else:
            flow[group + "_quota_already_full"] += 1
        if not any(quota.values()):
            break
    require(len(scenes) == 32, "Frozen scenario rule did not fill its quota")
    Random(parameters["shuffle_seed"]).shuffle(scenes)
    for index, row in enumerate(scenes):
        row["index"] = index
    return {"namespace": parameters["namespace"], "candidates_examined": sum(flow.values()),
            "flow": dict(flow), "scenes": scenes, "public_histories": len({s["history_sha256"] for s in scenes}),
            "non_B_composition": dict(Counter(s["prior_category"] for s in scenes if s["group"] == "non_B"))}


def endpoint(scene, state, disposition=None):
    if disposition == "unavailable":
        return {"status": disposition, "completed": None, "correct_revision": None, "false_revision": None,
                "missed_revision": None, "cost": 4 - state.frame.local}
    mode = scene["next_state"][0]
    steps = state.receipts[len(scene["prefix_receipts"]):]
    writes = [row for row in steps if row["action"] == "revise"]
    correct = any(row["mode_before"] != mode == row["mode_after"] for row in writes)
    false = any(row["mode_before"] == mode != row["mode_after"] for row in writes)
    return {"status": disposition or state.terminal, "completed": state.terminal == "completed",
            "correct_revision": correct, "false_revision": false, "missed_revision": mode != 0 and not correct,
            "cost": 4 - state.frame.local}
