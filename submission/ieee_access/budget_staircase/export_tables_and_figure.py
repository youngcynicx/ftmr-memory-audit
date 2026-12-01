"""Export the independently verified W2 staircase tables and plots."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


REMAINDERS = {
    "natural_q1": "Recorded global balance + natural q1",
    "fixed_10_cap_5": "Ten-unit reserve + task-5 cap of five",
}
BUDGETS = (3, 4, 5, 6, 7)
ARMS = {"D0": "D0-omit", "D2": "D2", "audit": "Override"}
CONTRASTS = {"D2_minus_D0": "D2 minus D0-omit", "audit_minus_D2": "Override minus D2"}
PROBABILITY_FIELDS = {"reference_probe_used", "next_memory_valid"}
RATE_SUFFIXES = ("completed", "audit", "false_revision", "correct_revision", "missed_revision", "initial_stale")


def load_results(path):
    receipt = json.loads((path / "independent.json").read_bytes())
    if receipt["status"] != "verified":
        raise ValueError("Expected an independently verified capture")
    for name, digest in receipt["files"].items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input digest changed: {name}")
    summary = json.loads((path / "summary.json").read_bytes())
    gates = json.loads((path / "path-gate-summary.json").read_bytes())
    return summary, gates


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def unit(metric, difference):
    if metric in PROBABILITY_FIELDS or metric.endswith(RATE_SUFFIXES):
        return "percentage_points" if difference else "percent"
    if metric.endswith("cost"):
        return "action_units"
    return "utility_units" if metric == "utility" else "expected_completed_tasks"


def export_csv(summary, gates, out):
    metrics, mechanisms, comparisons = [], [], []
    for schedule in REMAINDERS:
        for local in BUDGETS:
            name = f"{schedule}_L{local}"
            cell = summary["cells"][name]
            ident = {"remainder": schedule, "local": local}
            for scope, arms in cell["arm_means"].items():
                for arm, scores in arms.items():
                    for key, value in sorted(scores.items()):
                        units = unit(key, difference=False)
                        metrics.append({**ident, "scope": scope, "arm_or_contrast": ARMS[arm],
                                        "metric": key, "unit": units, "value": value * (100 if units == "percent" else 1)})
            for contrast, scopes in cell["contrasts"].items():
                for scope, estimates in scopes.items():
                    for key, stats in sorted(estimates.items()):
                        units = unit(key, difference=True)
                        metrics.append({**ident, "scope": scope, "arm_or_contrast": CONTRASTS[contrast], "metric": key,
                                        "unit": units, "value": stats["mean"] * (100 if units == "percentage_points" else 1)})
            for key, value in sorted(cell["trigger"].items()):
                units = "posterior_mass" if key == "B_weight_sum" else ("percent" if key.startswith("P_") else "percentage_points")
                mechanisms.append({**ident, "scope": "see_metric", "metric": key, "unit": units,
                                   "value": ("undefined" if value is None else value * (1 if units == "posterior_mass" else 100))})
            for scope, estimates in gates[name].items():
                for key, value in sorted(estimates.items()):
                    mechanisms.append({**ident, "scope": scope, "metric": key, "unit": "percent", "value": 100 * value})

    def add_comparisons(family, schedule, comparison, results, bound):
        for endpoint, entry in results.items():
            lo, hi = entry[bound] if bound else (None, None)
            comparisons.append({"analysis": family, "remainder": schedule, "comparison": comparison,
                                "endpoint": endpoint, "estimate_pp": 100 * entry["mean"],
                                "lower_pp": 100 * lo if lo is not None else "",
                                "upper_pp": 100 * hi if hi is not None else "",
                                "positive_histories": entry["positive_histories"],
                                "negative_histories": entry["negative_histories"],
                                "zero_histories": entry["zero_histories"]})

    add_comparisons("primary_bonferroni", "natural_q1", "7_minus_5", summary["primary_natural_L7_minus_L5"], "bonferroni_interval")
    for schedule, cases in summary["descriptive_adjacent_high_minus_low"].items():
        for label, endpoints in cases.items():
            add_comparisons("descriptive_adjacent", schedule, label, endpoints, None)
    for local, endpoints in summary["descriptive_fixed_minus_natural_at_same_L"].items():
        add_comparisons("descriptive_fixed_minus_natural", "both", f"L{local}", endpoints, None)
    write_csv(out / "arm-metrics.csv", list(metrics[0]), metrics)
    write_csv(out / "trigger-and-path-mass.csv", list(mechanisms[0]), mechanisms)
    write_csv(out / "staircase-contrasts.csv", list(comparisons[0]), comparisons)


def budget_figure(summary, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#272d39"})
    blue, plum, green = "#1a5d99", "#ae3b66", "#007667"
    gray = "#4b5563"
    fig, ax = plt.subplots(3, 2, figsize=(11.25, 8.7), sharex=True, sharey="row", layout="constrained")
    for i, (schedule, title) in enumerate(REMAINDERS.items()):
        cs = [summary["cells"][f"{schedule}_L{local}"] for local in BUDGETS]
        axes = ax[:, i]
        axes[0].set_title(title, fontweight="bold", pad=12)
        for metric, color, marker in (("reference_probe_used", blue, "o"), ("current_audit", gray, "s"),
                                      ("next_audit", green, "^")):
            axes[0].plot(BUDGETS, [100 * row["arm_means"]["overall"]["D2"][metric] for row in cs],
                         color=color, marker=marker, ms=5, lw=1.45)
        for key, color, marker in (("P_T", blue, "o"), ("P_T_given_B", plum, "D")):
            axes[1].plot(BUDGETS, [100 * row["trigger"][key] for row in cs],
                         color=color, marker=marker, ms=5, lw=1.45)
        for scope, color, marker in (("overall", blue, "o"), ("B", plum, "D")):
            key = f"override_completion_{scope}"
            points = [row["descriptive_estimates"][key] for row in cs]
            y = [100 * entry["estimate"] for entry in points]
            low, high = zip(*(entry["marginal_95_percentile_interval"] for entry in points), strict=True)
            interval = [[v - 100 * lo for v, lo in zip(y, low, strict=True)],
                        [100 * hi - v for v, hi in zip(y, high, strict=True)]]
            axes[2].errorbar(BUDGETS, y, yerr=interval, color=color,
                             marker=marker, markersize=5, capsize=3, lw=1.45)
        axes[2].set(xlabel="Task-4 local allowance after the paid failure (units)", xticks=BUDGETS, xlim=(2.75, 7.25))
        axes[2].axhline(0, color="#949eab", lw=0.9, zorder=0)
        for axis in axes:
            axis.grid(axis="y", color="#d8dde6", lw=0.75)
            axis.yaxis.set_major_locator(MaxNLocator(5))
            axis.set_axisbelow(True)

    def legend(axis, names, colors, markers, **kwargs):
        lines = [Line2D([0], [0], color=color, lw=1.45, marker=marker, ms=5)
                 for color, marker in zip(colors, markers, strict=True)]
        axis.legend(lines, names, frameon=True, framealpha=0.95, facecolor="white", edgecolor="none", fontsize=8, **kwargs)

    ax[0, 0].set_ylabel("D2 path probability (%)")
    ax[1, 0].set_ylabel("Override trigger probability (%)")
    ax[2, 0].set_ylabel("Task-5 completion difference (pp)\nOverride minus D2")
    legend(ax[0, 0], ("Probe purchase", "Own audit on task 4", "Own audit on task 5"),
           (blue, gray, green), ("o", "s", "^"), loc="lower right")
    legend(ax[1, 0], ("Overall", "Initial B"), (blue, plum), ("o", "D"), loc="upper left")
    legend(ax[2, 0], ("Overall", "Initial B"), (blue, plum), ("o", "D"), loc="upper left")
    fig.suptitle("W2 local allowance staircase", fontsize=16, fontweight="bold")
    fig.supxlabel("Error bars show descriptive marginal 95% paired percentile intervals.", fontsize=9, color=gray)
    fig.savefig(out / "budget-staircase.png", dpi=200)
    fig.savefig(out / "budget-staircase.pdf", metadata={"Title": "W2 local allowance staircase",
                                                        "CreationDate": datetime(2026, 11, 19, tzinfo=timezone.utc)})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    summary, gates = load_results(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    export_csv(summary, gates, args.out)
    budget_figure(summary, args.out)


if __name__ == "__main__":
    main()
