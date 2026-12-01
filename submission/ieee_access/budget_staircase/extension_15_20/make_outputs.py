"""Export auditable budget tables and plots from the verified extension."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))
from export_tables_and_figure import ARMS, CONTRASTS, load_results, unit, write_csv


ENDPOINTS = ("D2_purchase", "override_completion_overall", "override_completion_B")
SCOPES = ("overall", "B")


def export_csv(out, summary, gates):
    results = summary["effective_cells_including_L7_reference"]
    metrics, paths, comparisons = [], [], []
    for label, effective in summary["nominal_to_effective"].items():
        schedule, local = label.rsplit("_L", 1)
        row = {"schedule": schedule, "nominal_local": local, "effective_local": effective.rsplit("_L", 1)[1]}
        cell = results[effective]
        for scope in SCOPES:
            entries = {ARMS[a]: scores for a, scores in cell["arm_means"][scope].items()}
            entries.update({CONTRASTS[a]: {metric: value["mean"] for metric, value in scopes[scope].items()}
                            for a, scopes in cell["contrasts"].items()})
            for arm, scores in entries.items():
                for metric, value in scores.items():
                    units = unit(metric, difference=arm in CONTRASTS.values())
                    scale = 100 if units in {"percent", "percentage_points"} else 1
                    metrics.append({**row, "scope": scope, "arm_or_contrast": arm, "metric": metric,
                                    "unit": units, "value": value * scale})
            for key, value in gates[effective][scope].items():
                paths.append({**row, "scope": scope, "metric": key, "unit": "percent", "value": value * 100})
            for arm, release in cell["next_local_release"][scope].items():
                for next_local, value in release.items():
                    paths.append({**row, "scope": scope, "metric": f"{ARMS[arm]}_task5_release_{next_local}",
                                  "unit": "percent", "value": value * 100})
        for key, value in cell["trigger"].items():
            units = "posterior_mass" if key == "B_weight_sum" else ("percent" if key.startswith("P_") else "percentage_points")
            scale = 1 if units == "posterior_mass" else 100
            paths.append({**row, "scope": "see_metric", "metric": key, "unit": units,
                          "value": "undefined" if value is None else value * scale})
    for family, cases in (("primary_bonferroni", summary["primary"]), ("descriptive", summary["descriptive_contrasts"])):
        for name, endpoints in cases.items():
            for endpoint in ENDPOINTS:
                row = endpoints[endpoint]
                low, high = row.get("bonferroni_interval", ("", ""))
                comparisons.append({"family": family, "comparison": name, "endpoint": endpoint,
                                    "estimate_pp": 100 * row["mean"], "lower_pp": 100 * low if low != "" else low,
                                    "upper_pp": 100 * high if high != "" else high,
                                    "positive_histories": row["positive_histories"],
                                    "negative_histories": row["negative_histories"],
                                    "zero_histories": row["zero_histories"]})
    for file, rows in (("arm-metrics.csv", metrics), ("release-and-trigger.csv", paths), ("comparisons.csv", comparisons)):
        write_csv(out / file, list(rows[0]), rows)


def plot(out, summary, original):
    prior = original["cells"]
    effective = summary["effective_cells_including_L7_reference"]
    mapping = summary["nominal_to_effective"]

    def find(schedule, local):
        key = f"{schedule}_L{local}"
        return effective[mapping[key]] if key in mapping else prior[key]

    style = (("o", "#1a5d99"), ("s", "#ae3b66"))
    original_levels = (3, 4, 5, 6, 7, 15, 20)
    reserves = (10, 15, 20)
    configurations = (
        ("Local allowance", original_levels, ("Natural q1", "Fixed global 10"),
         [[find(schedule, l) for l in original_levels] for schedule in ("natural_q1", "fixed_10_cap_5")]),
        ("Fixed global balance", reserves, ("Nominal local 15", "Nominal local 20"),
         [[find(f"fixed_{g}_cap_5", l) for g in reserves] for l in (15, 20)]),
    )
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#272d39"})
    fig, ax = plt.subplots(3, 2, figsize=(10.7, 8.4), sharex="col", sharey="row", layout="constrained")
    for col, (heading, points, labels, data) in enumerate(configurations):
        axes = ax[:, col]
        axes[0].set_title(heading, fontweight="bold", pad=10)
        legend = []
        for j, (rows, label) in enumerate(zip(data, labels, strict=True)):
            marker, color = style[j]
            marker_options = dict(marker=marker, color=color, linestyle="none", markeredgewidth=1.3,
                                  markerfacecolor=color if not j else "none", markersize=6 if not j else 9)
            legend.append(Line2D([], [], label=label, **marker_options))
            axes[0].plot(points, [100 * row["arm_means"]["overall"]["D2"]["reference_probe_used"] for row in rows],
                         **marker_options)
            axes[1].plot(points, [100 * row["trigger"]["P_T"] for row in rows], **marker_options)
            for scope, scope_color in (("overall", "#1a5d99"), ("B", "#ae3b66")):
                key = f"override_completion_{scope}"
                axes[2].plot(points, [100 * row["descriptive_estimates"][key]["estimate"] for row in rows],
                             **(marker_options | {"color": scope_color, "markerfacecolor": scope_color if not j else "none"}))
        axes[0].legend(handles=legend, loc="upper right", fontsize=8, frameon=True, edgecolor="none")
        axes[2].axhline(0, color="#8b95a1", lw=0.9, zorder=0)
        axes[2].set(xlabel="Nominal local allowance (units)" if col == 0 else "Global cutoff balance (units)",
                    xticks=points, xlim=(min(points)-0.9, max(points)+0.9))
        for axis in axes:
            axis.grid(axis="y", color="#e0e5ed", lw=0.8)
            axis.set_axisbelow(True)
    for axis, label in zip(ax[:, 0], ("D2 purchase (%)", "Override reach (%)",
                                     "Task-5 completion difference (pp)\nOverride minus D2"), strict=True):
        axis.set_ylabel(label)
    colors = [Line2D([], [], color=color, linewidth=2, label=name)
              for name, color in (("Overall", "#1a5d99"), ("Initial B", "#ae3b66"))]
    ax[2, 0].legend(handles=colors, loc="upper right", fontsize=8, frameon=True, edgecolor="none")
    fig.suptitle("W2 local and global budget extension", fontsize=15, fontweight="bold")
    fig.supxlabel("At fixed global 10 or 15, both nominal local settings share an effective allowance.", fontsize=9, color="#4b5563")
    fig.savefig(out / "budget-extension.png", dpi=200)
    fig.savefig(out / "budget-extension.pdf", metadata={"Title": "W2 local and global budget extension",
                                                        "CreationDate": datetime(2026, 11, 19, tzinfo=timezone.utc)})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary, gates = load_results(args.results)
    original, _ = load_results(DIR.parent / "results")
    args.out.mkdir(parents=True, exist_ok=True)
    export_csv(args.out, summary, gates)
    plot(args.out, summary, original)


if __name__ == "__main__":
    main()
