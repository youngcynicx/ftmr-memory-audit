"""Produce the three article figures and numeric LaTeX fragments from verified archives."""

import csv
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle


HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "projects/bayesian-memory-maze/paper"
RESULT = HERE / "ablation/results/summary.json"
INK = "#192f42"
MUTED = "#485d6e"
TEAL = "#08777b"
WARM = "#9a431c"
GRID = "#d9e3e9"
LIGHT = "#edf4f7"
DATE = datetime(2026, 11, 18, tzinfo=timezone.utc)
CELLS = ("natural", "A", "B", "fixed_5_10")
CELL_NAMES = {"natural": "Recorded / natural", "A": "Recorded / fixed",
              "B": "Five / natural", "fixed_5_10": "Five / fixed"}


def read(path):
    return json.loads(path.read_bytes())


def percent(value):
    return f"{100 * value:.3f}"


def signed(value):
    return f"{100 * value:+.3f}" if value else "0.000"


def interval(effect):
    endpoints = ", ".join("$" + signed(v) + "$" for v in effect["interval"])
    return "$" + signed(effect["estimate"]) + "$ [" + endpoints + "]"


def save(fig, stem, description):
    destination = HERE / "figures"
    destination.mkdir(exist_ok=True)
    base = destination / stem
    fig.savefig(base.with_suffix(".pdf"), metadata={"Title": description, "CreationDate": DATE})
    fig.savefig(base.with_suffix(".svg"), metadata={"Title": description, "Date": DATE.isoformat()})
    fig.savefig(base.with_suffix(".png"), dpi=300, metadata={"Title": description})
    plt.close(fig)


def box(ax, x, y, w, h, head, body, edge=TEAL, fill="white"):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.010",
                          facecolor=fill, edgecolor=edge, linewidth=1)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * .68, head, ha="center", va="center", weight="bold", color=INK)
    ax.text(x + w / 2, y + h * .32, body, ha="center", va="center", color=MUTED, fontsize=8)


def arrow(ax, a, b, color=MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9,
                                linewidth=1, color=color))


def methods():
    fig, ax = plt.subplots(figsize=(7.16, 3.0))
    fig.subplots_adjust(left=.005, right=.995, bottom=.02, top=.99)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.02, .95, "Public decisions and write authority", color=INK, weight="bold", fontsize=10)
    box(ax, .02, .73, .23, .16, "Failed attempt", "Public outcome and version")
    box(ax, .35, .73, .24, .16, "Belief update", "Rule, faults and drift rate")
    box(ax, .70, .73, .28, .16, "Planner", "Belief and both balances")
    arrow(ax, (.25, .81), (.35, .81))
    arrow(ax, (.59, .81), (.70, .81))
    ax.text(.02, .63, "One possible sequence after the failure", color=INK, weight="bold")
    box(ax, .02, .41, .205, .16, "Probe (1)", "Updates belief")
    box(ax, .275, .41, .20, .16, "Audit (2)", "Noisy rule report", WARM)
    box(ax, .525, .41, .205, .16, "Revision (1)", "Fresh conflict required", WARM)
    box(ax, .78, .41, .20, .16, "Attempt (1)", "Uses active version")
    for a, b in ((.225, .275), (.475, .525), (.730, .780)):
        arrow(ax, (a, .49), (b, .49))
    ax.text(.50, .36, "A revision creates a new version   |   Path cost: 1 + 2 + 1 + 1 = 5 units",
            ha="center", va="center", fontsize=8.8, color=INK)
    ax.hlines(.295, .02, .98, color=GRID, linewidth=1.0)
    ax.text(.02, .238, "Private scoring", color=INK, weight="bold", fontsize=10)
    box(ax, .02, .035, .48, .15, "Latent rule and door faults",
        "A stale rule and a transient jam are possible causes", MUTED, LIGHT)
    box(ax, .62, .035, .36, .15, "Score policy traces",
        "Completion, revisions and cost", MUTED, LIGHT)
    arrow(ax, (.50, .11), (.62, .11))
    arrow(ax, (.94, .408), (.94, .188))
    ax.text(.925, .244, "Public action trace", color=MUTED, ha="right", fontsize=7.5)
    save(fig, "fig1-method", "Public decision and private scoring boundary")


def forest(data):
    fig, ax = plt.subplots(figsize=(3.50, 1.75))
    fig.subplots_adjust(left=.22, right=.96, top=.77, bottom=.28)
    ax.axvline(0, color=MUTED, linewidth=.8)
    for y, scope in enumerate(("B", "overall")):
        fixed = data["fixed_5_10"][scope]
        effect = 100 * fixed["estimate"]
        low, high = (100 * value for value in fixed["interval"])
        ax.errorbar(effect, y, xerr=[[effect - low], [high - effect]], fmt="o",
                    color=TEAL, capsize=3, markersize=4, linewidth=1.4,
                    label="Five / fixed" if y == 0 else None)
        ax.annotate(f"{effect:+.3f}", (effect, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", color=TEAL, fontsize=8)
        assert data["natural"][scope] == {"estimate": 0.0, "interval": [0.0, 0.0]}
        ax.scatter(0, y, marker="s", s=22, facecolor="white", edgecolor=MUTED, zorder=4,
                   label="Recorded / natural" if y == 0 else None)

    ax.set(xlim=(-1.08, 1.08), ylim=(-.40, 1.68), xticks=[-1, -.5, 0, .5, 1],
           xlabel="Task-5 completion difference (pp)")
    ax.set_yticks([0, 1], ["Initial B", "Overall"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=.6, linestyle=":")
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.50, .99),
               ncol=2, frameon=False, fontsize=8.2, columnspacing=1.2, handletextpad=.4)
    save(fig, "fig2-forest", "Fixed and natural completion contrasts")


def mechanisms(trigger, staircase):
    fig = plt.figure(figsize=(7.16, 4.88))
    grid = fig.add_gridspec(2, 2, left=.102, right=.977, top=.93, bottom=.11, hspace=.80,
                            wspace=.36, height_ratios=[.86, 1.45])
    a, b, c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    a.axis("off")
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.text(0, 1.09, "(a) Trigger composition at fixed 5/10", weight="bold", color=INK)
    a.text(0, .80, f"Trigger: {percent(trigger['P_T'])}% of eligible mass", color=INK)
    a.text(0, .64, f"Initial B and trigger: {percent(trigger['P_B_and_T'])}% of eligible mass", color=INK)
    share = trigger["P_B_given_T"]
    a.add_patch(Rectangle((0, .352), share * .97, .105, color=TEAL))
    a.add_patch(Rectangle((share * .97, .352), (1 - share) * .97, .105, color="#bfcdd6"))
    a.annotate(f"{percent(share)}% initial B", xy=(share*.485, .352), xytext=(0, .16), xycoords="data",
               textcoords="data", arrowprops={"arrowstyle":"-", "color":TEAL}, color=TEAL, weight="bold")
    a.text(.97, .16, f"{percent(1-share)}% other", ha="right", color=MUTED)
    b.set_title("(b) Completion on triggered paths", loc="left", weight="bold", color=INK, pad=11, fontsize=9)
    values = [100 * trigger[name] for name in ("completion_delta_given_B_and_T", "completion_delta_given_nonB_and_T")]
    b.axvline(0, color=MUTED, linewidth=.8)
    for y, (value, color) in enumerate(zip(values[::-1], (WARM, TEAL), strict=True)):
        b.barh(y, value, height=.25, color=color)
        b.text(value + (.8 if value > 0 else -.8), y, f"{value:+.2f}", va="center",
               ha="left" if value > 0 else "right", fontsize=8, color=color)
    b.set(xlim=(-16, 45), ylim=(-.42, 1.42), yticks=[0,1], yticklabels=["Other","Initial B"], xticks=[-10,0,10,20,30,40])
    b.tick_params(axis="y", length=0)
    b.set_xlabel("Conditional difference (pp)", fontsize=8)
    for name in ("top", "right", "left"):
        b.spines[name].set_visible(False)
    fig.text(.102, .583, f"Fixed 5/10 overall: {100*trigger['B_contribution_to_overall']:+.3f} pp from initial B"
             f" and {100*trigger['nonB_contribution_to_overall']:+.3f} pp from other paths"
             f" = {100*trigger['completion_delta_overall']:+.3f} pp",
             fontsize=8.6, color=INK)
    c.set_title(r"(c) Natural continuation ($q_1$)", loc="left", weight="bold", color=INK, fontsize=10)
    levels = [r["local"] for r in staircase]
    for field, label, color, marker, size in [
        ("purchase", "Task 4: buys probe", TEAL, "o", 8),
        ("trigger", "Task 5: replaces retry with audit", WARM, "D", 4),
    ]:
        values = [r[field] for r in staircase]
        c.plot(levels[:5], values[:5], color=color, linewidth=1.05, zorder=2)
        c.plot(levels, values, linestyle="none", marker=marker, markersize=size, color=color,
               markerfacecolor="white" if field == "purchase" else color, label=label, zorder=3)
        for x, value in zip(levels[-2:], values[-2:], strict=True):
            note = "0% (exact)" if value == 0 else f"{value:.2f}%"
            c.annotate(note, (x, value), xytext=(0, 8), textcoords="offset points",
                       ha="center", color=color, fontsize=8.4)
    c.set(xlim=(2.4, 21.1), ylim=(-4, 69), xticks=levels, yticks=[0, 20, 40, 60],
          xlabel="Task-4 local units left after the failed attempt",
          ylabel="Eligible path mass (%)")
    c.axhline(0, color=MUTED, linewidth=.7, zorder=1)
    c.grid(axis="y", color=GRID, linewidth=.6)
    c.set_axisbelow(True)
    for side in ("top", "right"):
        c.spines[side].set_visible(False)
    c.legend(loc="upper right", fontsize=8.4, frameon=False)
    save(fig, "fig3-trigger-budget", "Fixed-reserve audit outcomes and natural-budget probe and trigger probabilities")


def latex_file(name, content):
    out = HERE / "generated"
    out.mkdir(exist_ok=True)
    (out / name).write_text("% Generated by make_figures.py from the verified archives.\n" + content + "\n",
                            encoding="utf-8", newline="\n")


def table_row(*cells):
    return " & ".join(cells) + r" \\"


def write_tables(summary, validation, live, old):
    fixed = summary["cells"]["fixed_5_10"]
    crossed = summary["cells"]["B"]
    t = fixed["trigger"]
    display = {
        "DrawnWorlds": f"{summary['worlds']:,}", "EligibleWorlds": str(summary["eligible"]),
        "DistinctHistories": str(summary["histories"]), "ActualB": str(summary["actual_B"]),
        "BMass": f"{t['B_weight_sum']:.3f}", "FixedOverall": signed(t["completion_delta_overall"]),
        "FixedB": signed(t["completion_delta_B"]), "CrossOverall": signed(crossed["trigger"]["completion_delta_overall"]),
        "CrossB": signed(crossed["trigger"]["completion_delta_B"]),
        "ProbeFive": percent(fixed["arm_means"]["overall"]["D2"]["reference_probe_used"]),
        "TProb": percent(t["P_T"]), "BGivenT": percent(t["P_B_given_T"]), "BAndT": percent(t["P_B_and_T"]),
        "TriggeredBChange": signed(t["completion_delta_given_B_and_T"]),
        "TriggeredOtherChange": signed(t["completion_delta_given_nonB_and_T"]),
        "BContribution": signed(t["B_contribution_to_overall"]), "OtherContribution": signed(t["nonB_contribution_to_overall"]),
        "FixedFalseRise": percent(fixed["contrasts"]["audit_minus_D2"]["overall"]["next_false_revision"]),
        "FixedBMissDrop": percent(-fixed["contrasts"]["audit_minus_D2"]["B"]["next_missed_revision"]),
        "FixedExtraUnits": f"{fixed['contrasts']['audit_minus_D2']['overall']['cost']:.3f}",
        "FixedUtilityDelta": f"{fixed['contrasts']['audit_minus_D2']['overall']['utility']:.5f}",
        "OpposingCount": str(old["opposing_directions"]["audit_minus_D2"]["count"]),
        "OpposingHistories": str(old["opposing_directions"]["audit_minus_D2"]["distinct_count"]),
        "OlderProbeB": interval(old["next_completion"]["D2_minus_D0"]["B"]),
        "APICalls": str(live["meter"]["requests"]), "APIFee": live["meter"]["documented_usage_cost_usd"],
    }
    latex_file("numbers.tex", "\n".join(r"\newcommand{\%s}{%s}" % (key, value) for key, value in display.items()))
    primary = summary["primary_local_change"]
    latex_file("primary-rows.tex", "\n".join(table_row(name, interval(primary[k]["overall"]), interval(primary[k]["B"]))
               for name, k in ((r"Natural + $q_1$", "natural_q1"), ("Fixed 10/cap 5", "fixed_10_cap_5"))))
    api_rows = []
    for label, key in (("Initial B","B"), ("Other", "non_B"), ("All", "all")):
        group = live["groups"][key]
        n = group["all_pairs"]["scenes"]
        forks = group["common_choices"]["retry"]
        outcome = group["all_pairs"]["metrics"]["completed"]
        api_rows.append(table_row(label, str(n), str(forks), str(n-forks),
                                  f"{outcome['autonomous_sum']}/{n}", f"{outcome['override_sum']}/{n}"))
    latex_file("api-rows.tex", "\n".join(api_rows))
    contrasts = validation["interval_family"]
    labels = ((r"D2 $-$ D0-fair at $q_1$", "diagnosis_q1"), ("Diagnosis by release", "diagnosis_by_release"),
              ("Hierarchy minus adaptive", "hierarchy_over_adaptive"), ("Two minus one task", "two_over_one_task"))
    latex_file("sequence-rows.tex", "\n".join(table_row(label, interval(contrasts[k])) for label,k in labels))
    latex_file("cell-contrast-rows.tex", "\n".join(table_row(CELL_NAMES[c], interval(summary["cells"][c]["audit_completion"]["overall"]),
                 interval(summary["cells"][c]["audit_completion"]["B"])) for c in CELLS))
    frac_metrics = ("current_completed", "next_completed", "current_false_revision", "next_false_revision",
                    "current_missed_revision", "next_missed_revision", "current_audit", "next_audit", "reference_probe_used")
    for scope, outfile in (("overall", "absolute-overall-rows.tex"), ("B", "absolute-B-rows.tex")):
        rows = []
        for cell in CELLS:
            for arm, label in (("D0", "D0-omit"), ("D2", "D2"), ("audit", "Override")):
                score = summary["cells"][cell]["arm_means"][scope][arm]
                rows.append(table_row(CELL_NAMES[cell], label, *(f'{100*score[m]:.2f}' for m in frac_metrics),
                                      f"{score['cost']:.3f}", f"{score['utility']:.4f}"))
        latex_file(outfile, "\n".join(rows))


def staircase_tables():
    source = HERE / "budget_staircase"
    natural = []
    cells = {}
    macro_values = {}
    primary_rows = []
    adjacent_rows = []
    schedules = {"natural_q1": "Natural", **{f"fixed_{g}_cap_5": f"Fixed {g}" for g in (10, 15, 20)}}

    def rows(directory, filename):
        with (directory / filename).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def signed_points(value, digits):
        return f"{value:+.{digits}f}" if value else "0"

    for high in (False, True):
        directory = (source / "extension_15_20" if high else source) / "tables"
        def account(row):
            if high:
                return row["schedule"], int(row["nominal_local"]), int(row["effective_local"])
            return row["remainder"], int(row["local"]), int(row["local"])

        arms = {(account(r), r["arm_or_contrast"], r["scope"], r["metric"]): float(r["value"])
                for r in rows(directory, "arm-metrics.csv")}
        paths = {(account(r), r["scope"], r["metric"]): float(r["value"])
                 for r in rows(directory, "release-and-trigger.csv" if high else "trigger-and-path-mass.csv")
                 if r["value"] != "undefined"}
        digits = 4 if high else 3
        cell_rows = []
        for key in sorted({k[0] for k in arms}, key=lambda k: (list(schedules).index(k[0]), k[1])):
            schedule, level, effective = key
            buy = arms[key, "D2", "overall", "reference_probe_used"]
            trigger = paths[key, "overall", "replaceable_retry"]
            assert trigger == paths[key, "see_metric", "P_T"]
            all_delta, b_delta = (arms[key, "Override minus D2", group, "next_completed"]
                                  for group in ("overall", "B"))
            conditional = paths.get((key, "see_metric", "completion_delta_given_T"))
            assert (conditional is None) == (trigger == 0)
            cell_rows.append(table_row(schedules[schedule], str(level), str(effective),
                                       f"{buy:.3f}", f"{trigger:.3f}",
                                       *(f"${signed_points(x, digits)}$" for x in (all_delta, b_delta)),
                                       "---" if conditional is None else f"${conditional:+.3f}$"))
            if schedule == "natural_q1":
                natural.append(dict(local=level, purchase=buy, trigger=trigger))
                cells[level] = dict(clean=paths[key, "overall", "raw_zero_clean"],
                                    short=paths[key, "overall", "insufficient_funds"],
                                    audit=paths[key, "overall", "chooses_audit"],
                                    changed=paths[key, "overall", "raw_zero_audited_or_changed"],
                                    purchase=buy, trigger=trigger, overall=all_delta, B=b_delta,
                                    conditional=conditional)
        latex_file("staircase-" + ("high" if high else "low") + "-rows.tex", "\n".join(cell_rows))

        comparisons = rows(directory, "comparisons.csv" if high else "staircase-contrasts.csv")
        labels = {"7_minus_5": r"Natural, \(L=7\) vs. 5", "natural_L20_minus_L15": r"Natural, \(L=20\) vs. 15",
                  "fixed_G20_minus_G15_at_L15": r"\(L=15\), fixed \(G=20\) vs. 15"}
        endpoints = {"D2_purchase": "Probe purchase", "override_completion_overall": r"\(\Delta_{\rm all}\)",
                     "override_completion_B": r"\(\Delta_B\)"}
        primaries = {(r["comparison"], r["endpoint"]): r for r in comparisons
                     if r.get("family", r.get("analysis")) == "primary_bonferroni"}
        for comparison, label in labels.items():
            if (comparison, "D2_purchase") not in primaries:
                continue
            if primary_rows:
                primary_rows.append(r"\midrule")
            for endpoint, measure in endpoints.items():
                r = primaries[comparison, endpoint]
                estimate, low, upper = [signed_points(float(r[k]), digits)
                                        for k in ("estimate_pp", "lower_pp", "upper_pp")]
                primary_rows.append(table_row(label, measure, f"${estimate}$", f"$[{low}, {upper}]$"))
                if endpoint == "D2_purchase":
                    tag = {"7_minus_5": "Seven", "natural_L20_minus_L15": "Twenty",
                           "fixed_G20_minus_G15_at_L15": "Global"}[comparison]
                    macro_values[tag + "Contrast"] = estimate
                    macro_values[tag + "Interval"] = f"[{low}, {upper}]"
        if not high:
            differences = {}
            for r in comparisons:
                if r["analysis"] == "descriptive_adjacent":
                    differences.setdefault((r["remainder"], r["comparison"]), {})[r["endpoint"]] = float(r["estimate_pp"])
            for (schedule, comparison), metrics in differences.items():
                adjacent_rows.append(table_row(schedules[schedule], "$" + comparison.replace("_minus_", "-") + "$",
                                               *(f"${signed_points(metrics[k], 3)}$" for k in endpoints)))
    for level, name, fields in [
        (5, "Five", ("clean", "short", "audit", "overall", "B", "conditional", "trigger")),
        (7, "Seven", ("clean", "short", "audit", "overall", "B", "conditional", "trigger")),
        (15, "Fifteen", ("purchase", "changed")), (20, "Twenty", ("purchase", "trigger")),
    ]:
        for field in fields:
            value = cells[level][field]
            macro_values[name + field.capitalize()] = (signed_points(value, 3) if field in ("overall", "B", "conditional")
                                                       else f"{value:.3f}")
    latex_file("staircase-numbers.tex", "\n".join(r"\newcommand{\Step" + key + "}{" + value + "}"
                                                  for key, value in macro_values.items()))
    latex_file("staircase-primary-rows.tex", "\n".join(primary_rows))
    latex_file("staircase-adjacent-rows.tex", "\n".join(adjacent_rows))
    assert [r["local"] for r in natural] == [3, 4, 5, 6, 7, 15, 20]
    return natural


def main():
    summary = read(RESULT)
    verified = read(RESULT.with_name("independent.json"))
    digest = sha256(RESULT.read_bytes()).hexdigest()
    assert verified["status"] == "verified" and verified["summary_sha256"] == digest
    data = {
        "factorial_summary_sha256": digest,
        "cohort": {key: summary[key] for key in ("worlds", "eligible", "histories", "actual_B")},
        "forest": {cell: summary["cells"][cell]["audit_completion"] for cell in ("fixed_5_10", "natural")},
        "trigger_fixed": summary["cells"]["fixed_5_10"]["trigger"],
        "budget_mechanism": {
            cell: {"probe": row["arm_means"]["overall"]["D2"]["reference_probe_used"],
                   "trigger": row["trigger"]["P_T"], "ordinary_task5_audit": row["arm_means"]["overall"]["D2"]["next_audit"]}
            for cell, row in summary["cells"].items()},
    }
    matplotlib.rcParams.update({"font.size": 8.7, "font.family": "DejaVu Sans", "text.color": INK,
                                 "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                                 "axes.edgecolor": GRID, "axes.titlesize": 9.6, "pdf.fonttype": 42,
                                 "svg.fonttype": "none", "svg.hashsalt": "ftmr-ieee-figures", "axes.unicode_minus": False})
    data["natural_staircase_percent"] = staircase_tables()
    methods()
    forest(data["forest"])
    mechanisms(data["trigger_fixed"], data["natural_staircase_percent"])
    (HERE / "figures/figure-data.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8", newline="\n")
    write_tables(summary, read(PAPER / "validation/results/analysis.json"), read(PAPER / "natural-api/b-results/summary.json"),
                 read(PAPER / "w2-risk/results/summary.json"))


if __name__ == "__main__":
    main()
