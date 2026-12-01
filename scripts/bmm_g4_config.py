"""Read the public historical calibration and freeze inputs for local G4 experiments."""

from fractions import Fraction as F
import json

from bmm_g3_policy import PolicyFactory, PublicPolicy, model_from_rates, scaled_rates
from bmm_g3_protocol import REGISTRATION, REG_SHA, ROOT, git, read_json, sha
from bmm_g4_belief import HierarchicalPolicy


DIR = ROOT / "projects/bayesian-memory-maze/g4"
REGISTRY = (DIR / "G4-EXPERIMENT-REGISTRY.json").relative_to(ROOT).as_posix()
A_REGISTRATION = "c593381f5e51150bfb382736fadc407e02c43fd0"
G3_BASE = "69ce387b4111dcf9f9035ee33bb91d4a35f360cb"
G3_OUT = ROOT / "reports/ftmr-v4-g3"
G3_RECEIPT = "context/evidence/FTMR-V4-G3-EXECUTION.json"


def frozen_input(path, digest):
    raw = (ROOT / path).read_bytes()
    if sha(raw) != digest and sha(raw.replace(b"\r\n", b"\n")) != digest:
        raise ValueError(f"Historical artifact differs from its recorded SHA-256: {path}")


def historical_integrity():
    git("merge-base", "--is-ancestor", G3_BASE, "HEAD")
    receipt_names = ("B022-A-results", "FTMR-V3-R5", "FTMR-V4-G1-G2", "FTMR-V4-G2-1",
                     "FTMR-V4-G3-PREREG", "FTMR-V4-G3-EXECUTION")
    checked, absent = {}, []
    for name in receipt_names:
        path = f"context/evidence/{name}.json"
        if (ROOT / path).read_bytes().replace(b"\r\n", b"\n") != git("show", f"{G3_BASE}:{path}"):
            raise ValueError(f"Historical evidence receipt changed: {path}")
        receipt = read_json(ROOT / path)
        for artifact, digest in receipt.get("artifacts", {}).items():
            if (ROOT / artifact).is_file():
                frozen_input(artifact, digest)
                checked[artifact] = digest
            elif "G3" in name or "G2-1" in name:
                raise ValueError(f"Required historical artifact missing: {artifact}")
            else:
                absent.append(artifact)
    frozen_input(REGISTRATION, REG_SHA)
    checked[REGISTRATION] = REG_SHA
    return {"g3_base": G3_BASE, "receipt_names": receipt_names, "verified_sha256": checked,
            "older_local_artifacts_absent": absent}


class Configuration:
    """Build estimators from public rates and priors, without world inputs."""

    def __init__(self):
        registry = read_json(ROOT / REGISTRY)
        self.registry = {"g3_base": registry["g3_base"], "g4_a": registry["g4_a"]}
        if self.registry["g3_base"] != G3_BASE:
            raise ValueError("G4 registry changed its G3 evidence base")
        registered_a = registry["g4_a"]
        spec = read_json(ROOT / REGISTRATION)
        self.doors = spec["world"]["task_doors"]
        self.emissions = spec["world"]["emissions_percent"]
        self.specs = spec["arms"]
        self.fitted_rates = read_json(G3_OUT / "fitted-transitions.json")["rates"]
        self.selected = read_json(G3_OUT / "selected-configs.json")
        self.fixed_rates = scaled_rates(self.fitted_rates, self.selected["dynamic"]["parameters"],
                                        self.specs["dynamic"]["clip_kappa"])
        hypotheses = registered_a["rate_hypotheses"]
        self.names = tuple(h["name"] for h in hypotheses)
        self.kappas = tuple(F(h["kappa"]) for h in hypotheses)
        self.prior = tuple(F(h["prior"]) for h in hypotheses)
        self.on = F(registered_a["rule_stationary_on"])
        self.factory = PolicyFactory(self.emissions, self.fitted_rates, self.specs)
        self.exact_model = model_from_rates(self.emissions, self.fitted_rates, exact=True)
        self.exact_fixed = model_from_rates(self.emissions, self.fixed_rates, exact=True)
        self.models = {
            exact: tuple(model_from_rates(self.emissions, self.rates(kappa), exact=exact) for kappa in self.kappas)
            for exact in (True, False)
        }

    def rates(self, kappa):
        return {**self.fitted_rates, "rule": {"p01": self.on * kappa, "p10": (1 - self.on) * kappa}}

    def make(self, method, *, exact=False):
        if method == "dynamic" and exact:
            return PublicPolicy(method, self.selected[method]["parameters"], self.exact_model,
                                transition_model=self.exact_fixed)
        if method in ("dynamic", "adaptive"):
            return self.factory.make(method, self.selected[method]["parameters"])
        if method not in ("hierarchical", "freeze_weights"):
            raise ValueError(f"Unknown G4 policy {method!r}")
        model = self.exact_model if exact else self.factory.fitted_model
        prior = self.prior if exact else tuple(map(float, self.prior))
        return HierarchicalPolicy(model, self.models[exact], prior, freeze_weights=method == "freeze_weights")
