"""
aggregate_strict_external_baselines.py

Produce the strict-protocol-matched external baseline table and paired
statistics (DART vs each baseline), following the strict panel's statistics
convention: seeds averaged within target, two-sided Wilcoxon, target-level
95% percentile bootstrap, Holm correction across methods per metric.

Inputs:
  - results/ccfa_completion/strict_external_baselines/run_metrics.csv
  - results/ccfa_completion/strict_product_line_excluded_10seed/run_metrics.csv (frozen DART archive)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "results" / "ccfa_completion" / "strict_external_baselines"
STRICT = ROOT / "results" / "ccfa_completion" / "strict_product_line_excluded_10seed"
OUTPUT = BASELINE / "paired_statistics"
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260814
METRICS = ("auc", "auc_pr", "balanced_accuracy", "mcc")


def bootstrap_ci(values, rng):
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(BOOTSTRAP_REPLICATES, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def fmt_p(value):
    """Display Holm p: '<0.0001' for tiny values (0.0000 looks like an exact zero)."""
    if value < 0.00005:
        return "<0.0001"
    return "{:.4f}".format(value)


def main():
    runs = pd.read_csv(BASELINE / "run_metrics.csv")
    strict = pd.read_csv(STRICT / "run_metrics.csv")

    # DART per target-seed
    dart = strict[["target_group", "target_dataset", "split_seed",
                   "dart_auc", "dart_auc_pr", "dart_balanced_accuracy", "dart_mcc"]].rename(
        columns={"dart_auc": "auc", "dart_auc_pr": "auc_pr",
                 "dart_balanced_accuracy": "balanced_accuracy", "dart_mcc": "mcc"}
    )
    dart["method"] = "DART-HDP"

    combined = pd.concat([runs, dart], ignore_index=True)
    missing = combined.isna().sum().sum()
    if missing:
        print("WARN missing values:", missing)

    # seed-average within target
    targets = combined.groupby(["target_group", "target_dataset", "method"], as_index=False)[
        list(METRICS)
    ].mean()

    methods = sorted(set(targets.method) - {"DART-HDP"})
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    summary_rows = []
    stat_rows = []
    for method in methods:
        for metric in METRICS:
            d = targets[targets.method == "DART-HDP"].set_index(["target_group", "target_dataset"])[metric]
            m = targets[targets.method == method].set_index(["target_group", "target_dataset"])[metric]
            delta = (d - m).dropna().to_numpy(dtype=float)
            lower, upper = bootstrap_ci(delta, rng)
            nonzero = delta[np.abs(delta) > 1e-15]
            test = wilcoxon(nonzero, alternative="two-sided") if len(nonzero) else None
            stat_rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "mean_dart_minus_baseline": float(delta.mean()),
                    "bootstrap_ci_lower": lower,
                    "bootstrap_ci_upper": upper,
                    "wins": int((delta > 1e-12).sum()),
                    "ties": int((np.abs(delta) <= 1e-12).sum()),
                    "losses": int((delta < -1e-12).sum()),
                    "wilcoxon_p": float(test.pvalue) if test else 1.0,
                    "targets": int(len(delta)),
                }
            )
        for metric in METRICS:
            summary_rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "baseline_mean": float(
                        targets[targets.method == method][metric].mean()
                    ),
                    "dart_mean": float(targets[targets.method == "DART-HDP"][metric].mean()),
                }
            )

    stats = pd.DataFrame(stat_rows)
    # Holm correction across methods within each metric
    stats["holm_p"] = np.nan
    for metric in METRICS:
        subset = stats[stats.metric == metric].sort_values("wilcoxon_p")
        indices = subset.index.tolist()
        m_count = len(indices)
        for rank, idx in enumerate(indices):
            raw = subset.loc[idx, "wilcoxon_p"]
            stats.loc[idx, "holm_p"] = min(1.0, raw * (m_count - rank))
    stats.to_csv(OUTPUT.parent / "paired_statistics.csv", index=False)

    # LaTeX table: per-method means + DART-minus-baseline AUC/AUC-PR stats
    summary = pd.DataFrame(summary_rows)
    wide = summary.pivot_table(index="method", columns="metric", values="baseline_mean").reset_index()
    dart_means = {m: float(targets[targets.method == "DART-HDP"][m].mean()) for m in METRICS}
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Strict protocol-matched external HDP baselines over 68 targets and ten seeds. "
        "Every method shares the strict row-identifier split, the same product-line-excluded source pool, "
        "the same seeds, and the same metric computation as DART-HDP under the frozen deployment protocol in "
        "Sections~4 and~5. The comparator set is prespecified to cover feature transformation, statistical "
        "alignment, manifold/kernel alignment, heterogeneous matching, and target-only pseudo-label families. "
        "DART-HDP preserves the anchor hard-decision vector by construction, so BAcc and MCC are reported only "
        "as secondary diagnostics. Statistics: target-level seed averaging; two-sided Wilcoxon tests; 95\\% "
        "percentile bootstrap over targets; Holm correction across methods per metric. Bracketed intervals are "
        "95\\% target-level bootstrap intervals for the DART-minus-baseline differences.}",
        "\\label{tab:strict_external_baselines}",
        "\\begin{tabular}{lccccccccccc}",
        "\\toprule",
        "Method & AUC & AUC-PR & BAcc & MCC & $\\Delta$AUC [CI] & $\\Delta$AUC-PR [CI] & W/T/L & Holm-$p$ (AUC) & Holm-$p$ (AUC-PR) \\\\",
        "\\midrule",
    ]
    for _, row in wide.iterrows():
        method = row["method"]
        s = stats[(stats.method == method)]
        dauc = s[s.metric == "auc"].iloc[0]
        dapr = s[s.metric == "auc_pr"].iloc[0]
        lines.append(
            "{0} & {1:.4f} & {2:.4f} & {3:.4f} & {4:.4f} & {5:+.4f} [{6:.4f}, {7:.4f}] & {8:+.4f} [{9:.4f}, {10:.4f}] & {11}/{12}/{13} & {14} & {15} \\\\".format(
                method.replace("-", "-"),
                row.get("auc", float("nan")),
                row.get("auc_pr", float("nan")),
                row.get("balanced_accuracy", float("nan")),
                row.get("mcc", float("nan")),
                dauc["mean_dart_minus_baseline"],
                dauc["bootstrap_ci_lower"],
                dauc["bootstrap_ci_upper"],
                dapr["mean_dart_minus_baseline"],
                dapr["bootstrap_ci_lower"],
                dapr["bootstrap_ci_upper"],
                int(dauc["wins"]), int(dauc["ties"]), int(dauc["losses"]),
                fmt_p(dauc["holm_p"]), fmt_p(dapr["holm_p"]),
            )
        )
    lines.append("\\midrule")
    lines.append(
        "DART-HDP & {0:.4f} & {1:.4f} & {2:.4f} & {3:.4f} & -- & -- & -- & -- & -- & -- \\\\".format(
            dart_means["auc"], dart_means["auc_pr"], dart_means["balanced_accuracy"], dart_means["mcc"]
        )
    )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    tex = "\n".join(lines) + "\n"
    (BASELINE / "strict_external_baselines.tex").write_text(tex, encoding="utf-8")
    print(tex)
    print("\nDART means:", dart_means)


if __name__ == "__main__":
    main()
