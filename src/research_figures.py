"""Render journal-readable audit figures from saved results, without fixed estimates."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullLocator, ScalarFormatter
import numpy as np
import pandas as pd

INK, ACCENT, GRAY = "#172A3A", "#7E2638", "#68727C"
FOREST_MODELS = {
    "replication_M1": "Primary model",
    "conflict_cluster_sensitivity": "Cluster by conflict",
    "all_recorded_corrected": "Include alleged support",
    "exclude_auxiliary_troop_presence": "Exclude auxiliary troop presence",
    "omit_conflict_type": "Omit conflict-type control",
}


def save_figure(fig, output_dir, name, dpi):
    fig.savefig(output_dir / f"{name}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def forest_plot(coefficients):
    rows = coefficients[coefficients.model.isin(FOREST_MODELS)].copy()
    if rows.model.duplicated().any() or set(rows.model) != set(FOREST_MODELS):
        raise ValueError("Expected exactly one row for each forest-plot specification.")
    rows = rows.set_index("model").loc[list(FOREST_MODELS)]
    valid = (rows.status.eq("ok") & np.isfinite(rows[["or", "ci_lo", "ci_hi"]]).all(axis=1)
             & rows.ci_lo.gt(0) & rows.ci_lo.le(rows["or"]) & rows["or"].le(rows.ci_hi))
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    y = np.arange(len(rows))[::-1]
    ax.axvline(1, color=GRAY, lw=1, ls="--", zorder=0)
    for index, (name, row) in enumerate(rows.iterrows()):
        label = "Not estimable"
        if valid.loc[name]:
            ax.errorbar(row["or"], y[index],
                        xerr=[[row["or"] - row.ci_lo], [row.ci_hi - row["or"]]],
                        fmt="o", ms=7, color=ACCENT if index == 0 else INK, capsize=3, lw=1.5)
            label = f"{row['or']:.2f} [{row.ci_lo:.2f}, {row.ci_hi:.2f}]"
        ax.text(1.04, y[index], label, transform=ax.get_yaxis_transform(), va="center", clip_on=False)
    # Include every valid interval, even if later analyses produce very wide CIs.
    low = min(1.0, rows.loc[valid, "ci_lo"].min()) if valid.any() else 0.5
    high = max(1.0, rows.loc[valid, "ci_hi"].max()) if valid.any() else 2.0
    padding = max(0.12, (np.log(high) - np.log(low)) * 0.12)
    ax.set_xscale("log")
    ax.set_xlim(np.exp(np.log(low) - padding), np.exp(np.log(high) + padding))
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=8))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    # Dense ticks are useful when all intervals lie near the null.
    if high / low < 5:
        ticks = np.geomspace(ax.get_xlim()[0], ax.get_xlim()[1], 4)
        ax.set_xticks(ticks, [f"{x:.2f}" for x in ticks])
    ax.set_yticks(y, list(FOREST_MODELS.values()))
    ax.set_xlabel("Odds ratio (log scale); 95% confidence interval")
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=12)
    fig.subplots_adjust(left=0.39, right=0.78, bottom=0.24, top=0.96)
    fig.text(0.02, 0.02, "Exploratory associations. Cluster-robust normal intervals; few clusters limit inference.", fontsize=9)
    return fig


def validation_comparisons(pooled, original_metrics=None):
    """Distinguish pooled out-of-sample AP from the original mean-fold AP."""
    comparisons = []
    if original_metrics is not None:
        selected = original_metrics[
            original_metrics.method.eq("predictive_group_cv")
            & original_metrics.model.eq("l2_logistic")
            & original_metrics.status.eq("ok")]
        if len(selected) != 2 or set(selected.specification) != {"baseline", "extended"}:
            raise ValueError("Expected one valid dyad-CV L2 row per specification.")
        s = selected.set_index("specification")
        comparisons.append(("Held-out dyads\n(mean-fold AP)",
                            s.loc["baseline", "average_precision_mean"],
                            s.loc["extended", "average_precision_mean"]))
    for scheme, rows in pooled.groupby("scheme", sort=False):
        if not rows.status.eq("ok").all():
            continue
        if len(rows) != 2 or set(rows.spec) != {"baseline", "extended"}:
            raise ValueError("Expected one pooled validation row per specification.")
        rows = rows.set_index("spec")
        label = ("Held-out conflicts" if scheme == "leave_conflict_out"
                 else f"Later years (from {scheme.removeprefix('temporal_')})")
        comparisons.append((label + "\n(pooled AP)", rows.loc["baseline", "ap"], rows.loc["extended", "ap"]))
    if not comparisons:
        return comparisons
    if not np.isfinite(np.asarray([r[1:] for r in comparisons], dtype=float)).all():
        raise ValueError("Validation AP values must be finite.")
    if not all(0 <= score <= 1 for row in comparisons for score in row[1:]):
        raise ValueError("Validation AP values must lie between 0 and 1.")
    return comparisons


def validation_plot(comparisons):
    fig, ax = plt.subplots(figsize=(10.8, max(3.8, 1.05 * len(comparisons) + 1.5)))
    for index, (_, baseline, extended) in enumerate(comparisons):
        y = len(comparisons) - index - 1
        ax.plot([extended, baseline], [y, y], color="#A5ACB3", lw=2)
        ax.plot(baseline, y, "o", color=INK, ms=9, label="Baseline" if index == 0 else None)
        ax.plot(extended, y, "D", color=ACCENT, ms=8, label="With breadth" if index == 0 else None)
        ax.annotate(f"{baseline:.3f}", (baseline, y), xytext=(0, 10), textcoords="offset points", color=INK, ha="center")
        ax.annotate(f"{extended:.3f}", (extended, y), xytext=(0, -20), textcoords="offset points", color=ACCENT, ha="center")
    values = [value for row in comparisons for value in row[1:]]
    ax.set_xlim(max(-0.04, min(values) - 0.08), min(1.04, max(values) + 0.08))
    ax.set_ylim(-0.6, len(comparisons) - 0.4)
    ax.set_yticks(np.arange(len(comparisons))[::-1], [row[0] for row in comparisons])
    ax.set_xlabel("Average precision (higher is better)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=12)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.subplots_adjust(left=0.34, right=0.96, top=0.80, bottom=0.25)
    fig.text(0.02, 0.02, "Compare specifications within each split. Test samples and prevalence differ across splits.", fontsize=9)
    return fig


def shape_plot(observed, profile):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.8))
    left.scatter(observed.breadth, observed["mean"], s=25 + observed["size"] * 3, color=INK)
    for row in observed.itertuples():
        left.annotate(f"n={row.size}", (row.breadth, row.mean),
                      xytext=(0, 9 if row.mean < 0.9 else -17), textcoords="offset points",
                      ha="center", fontsize=8)
    left.set(xlabel="Confirmed support-type breadth", ylabel="Observed War proportion", ylim=(-0.05, 1.13))
    left.set_title("A  Observed distribution", loc="left")
    right.plot(profile.breadth, profile.average_adjusted_probability, color=ACCENT, lw=2)
    right.fill_between(profile.breadth, profile.lo, profile.hi, color=ACCENT, alpha=0.15, lw=0)
    right.set(xlabel="Confirmed support-type breadth", ylabel="Average adjusted probability", ylim=(0, 1))
    right.set_title("B  Exploratory quadratic profile", loc="left")
    for ax in [left, right]:
        ax.set_xticks(range(int(observed.breadth.min()), int(observed.breadth.max()) + 1))
    fig.tight_layout(w_pad=2, rect=(0, 0.12, 1, 1))
    fig.text(0.02, 0.02, "Pointwise 95% delta-method intervals; standardized over observed covariates. Sparse tails limit interpretation.", fontsize=9)
    return fig


def render_figures(audit_dir, output_dir, original_metrics=None, dpi=300, font_size=12):
    if dpi < 72 or not 8 <= font_size <= 24:
        raise ValueError("Use dpi >= 72 and a font size between 8 and 24 points.")
    audit, output = Path(audit_dir), Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Figure output directory must be new or empty.")
    output.mkdir(parents=True, exist_ok=True)
    files = []
    style = {"font.family": "DejaVu Sans", "font.size": font_size,
             "axes.titlesize": font_size + 1, "axes.spines.top": False,
             "axes.spines.right": False, "axes.linewidth": 0.7, "pdf.fonttype": 42}
    with plt.rc_context(style):
        save_figure(forest_plot(pd.read_csv(audit / "sensitivity_coefficients.csv")), output, "breadth_forest", dpi)
        files.append("breadth_forest")
        comparisons = validation_comparisons(pd.read_csv(audit / "new_validation_pooled.csv"),
                                             pd.read_csv(original_metrics) if original_metrics else None)
        if comparisons:
            save_figure(validation_plot(comparisons), output, "validation_comparison", dpi)
            files.append("validation_comparison")
        if (audit / "average_adjusted_predictions.csv").exists():
            save_figure(shape_plot(pd.read_csv(audit / "observed_breadth.csv"),
                                   pd.read_csv(audit / "average_adjusted_predictions.csv")),
                        output, "breadth_shape", dpi)
            files.append("breadth_shape")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--original-metrics", type=Path, help="Optional original model_metrics.csv for held-out-dyad AP.")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--font-size", type=float, default=12)
    args = parser.parse_args()
    print("Rendered: " + ", ".join(render_figures(args.audit_dir, args.output_dir,
                                                 args.original_metrics, args.dpi, args.font_size)))


if __name__ == "__main__":
    main()
