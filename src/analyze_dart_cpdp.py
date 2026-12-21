from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


METRICS = ("balanced_accuracy", "auc", "auc_pr", "mcc", "gmean", "d2h")


def bootstrap_ci(values: np.ndarray, seed: int = 4206, iterations: int = 5000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(iterations, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def paired_stats(delta: pd.Series) -> dict[str, float | int]:
    values = delta.to_numpy(dtype=float)
    nonzero = values[np.abs(values) > 1e-12]
    test = wilcoxon(nonzero) if len(nonzero) else None
    lo, hi = bootstrap_ci(values)
    return {
        "mean_delta": float(values.mean()),
        "ci95_low": lo,
        "ci95_high": hi,
        "wins": int((values > 1e-12).sum()),
        "ties": int((np.abs(values) <= 1e-12).sum()),
        "losses": int((values < -1e-12).sum()),
        "wilcoxon_p": float(test.pvalue) if test is not None else 1.0,
    }


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(args.input)
    targets = frame[["target_group", "target_dataset"]].drop_duplicates()
    methods = sorted(frame["method"].unique())
    anchor = frame[frame.method.eq("PTT-Consensus")].set_index(["target_group", "target_dataset"])
    rows = []
    family_rows = []
    for method in [name for name in methods if name.startswith("DART-CPDP-")]:
        transfer_name = method.replace("DART-CPDP-", "")
        dart = frame[frame.method.eq(method)].set_index(["target_group", "target_dataset"])
        transfer = frame[frame.method.eq(transfer_name)].set_index(["target_group", "target_dataset"])
        for baseline_name, baseline in [("PTT-Consensus", anchor), (transfer_name, transfer)]:
            for metric in METRICS:
                stats = paired_stats(dart[metric] - baseline[metric])
                rows.append({
                    "method": method,
                    "baseline": baseline_name,
                    "metric": metric,
                    **stats,
                })
        delta = dart["auc_pr"] - anchor["auc_pr"]
        family = pd.DataFrame({
            "target_group": targets.set_index(["target_group", "target_dataset"]).index.get_level_values(0),
            "target_dataset": targets.set_index(["target_group", "target_dataset"]).index.get_level_values(1),
        }).set_index(["target_group", "target_dataset"])
        family["delta_auc_pr_vs_anchor"] = delta
        grouped = family.reset_index().groupby("target_group", as_index=False)["delta_auc_pr_vs_anchor"].agg(
            mean_delta="mean",
            wins=lambda values: int((values > 1e-12).sum()),
            ties=lambda values: int((np.abs(values) <= 1e-12).sum()),
            losses=lambda values: int((values < -1e-12).sum()),
        )
        grouped.insert(0, "method", method)
        family_rows.append(grouped)
    return pd.DataFrame(rows), pd.concat(family_rows, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "cpdp_dart_seed42" / "target_means.csv")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "cpdp_dart_seed42")
    args = parser.parse_args()
    stats, family = run(args)
    stats.to_csv(args.output / "statistical_comparisons.csv", index=False)
    family.to_csv(args.output / "family_deltas.csv", index=False)
    manifest = {
        "target_level_bootstrap_iterations": 5000,
        "bootstrap_seed": 4206,
        "wilcoxon_note": "Exploratory paired target-level test; only one seed was run.",
        "target_count": int(pd.read_csv(args.input)[["target_group", "target_dataset"]].drop_duplicates().shape[0]),
    }
    (args.output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    report = [
        "# DART-CPDP Statistical Analysis",
        "",
        "- All comparisons are paired by target dataset.",
        "- Bootstrap intervals are exploratory target-level intervals because this run uses one seed.",
        "",
        "## Statistical comparisons",
        "",
        stats.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Product-family deltas against PTT-Consensus",
        "",
        family.to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    (args.output / "DART_CPDP_STATISTICAL_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
