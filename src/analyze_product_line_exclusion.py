from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parent.parent
ORIGINAL = ROOT / "results" / "strict_label_free_gpu"
EXCLUDED = ROOT / "results" / "strict_product_line_excluded"
OUTPUT = ROOT / "results" / "ccfa_completion" / "product_line_exclusion_analysis"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)


def product_line(group: str, dataset: str) -> str:
    if group == "PROMISE":
        name = "xerces" if dataset == "xerces-init" else dataset.split("-", 1)[0]
        return "PROMISE/" + name
    return group + "/" + dataset


def load_csvs(root: Path, filename: str) -> pd.DataFrame:
    return pd.concat(
        [pd.read_csv(root / f"seed{seed}" / filename) for seed in SEEDS],
        ignore_index=True,
    )


def source_audit(root: Path, protocol: str) -> tuple[pd.DataFrame, dict]:
    rows = load_csvs(root, "selected_sources.csv")
    rows["target_product_line"] = [
        product_line(group, dataset)
        for group, dataset in zip(rows.target_group, rows.target_dataset)
    ]
    rows["source_product_line"] = [
        product_line(group, dataset)
        for group, dataset in zip(rows.source_group, rows.source_dataset)
    ]
    rows["same_group"] = rows.target_group == rows.source_group
    rows["same_product_line"] = rows.target_product_line == rows.source_product_line
    rows["protocol"] = protocol
    target_seed = rows.groupby(
        ["target_group", "target_dataset", "split_seed"], as_index=False
    ).agg(
        selected_source_count=("source_dataset", "size"),
        same_group_sources=("same_group", "sum"),
        same_product_line_sources=("same_product_line", "sum"),
    )
    target_seed["protocol"] = protocol
    summary = {
        "source_rows": int(len(rows)),
        "target_seed_pairs": int(len(target_seed)),
        "same_group_source_rows": int(rows.same_group.sum()),
        "same_product_line_source_rows": int(rows.same_product_line.sum()),
        "target_seed_pairs_with_same_product_line_source": int(
            (target_seed.same_product_line_sources > 0).sum()
        ),
    }
    return target_seed, summary


def protocol_summary(root: Path, protocol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = load_csvs(root, "run_metrics.csv")
    targets = runs.groupby(["target_group", "target_dataset"], as_index=False).mean(
        numeric_only=True
    )
    row = {
        "protocol": protocol,
        "targets": int(len(targets)),
        "runs": int(len(runs)),
    }
    for method in ("anchor", "dart"):
        for metric in ("balanced_accuracy", "mcc", "auc", "auc_pr"):
            row[f"{method}_{metric}"] = float(targets[f"{method}_{metric}"].mean())
    row["delta_auc"] = float(targets.delta_auc.mean())
    row["delta_auc_pr"] = float(targets.delta_auc_pr.mean())
    return targets, pd.DataFrame([row])


def safe_opportunity() -> pd.DataFrame:
    run_metrics = load_csvs(EXCLUDED, "run_metrics.csv").set_index(
        ["target_group", "target_dataset", "split_seed"]
    )
    rows = []
    for seed in SEEDS:
        modules = pd.read_csv(EXCLUDED / f"seed{seed}" / "module_predictions.csv.gz")
        for (group, dataset), frame in modules.groupby(
            ["target_group", "target_dataset"], sort=False
        ):
            labels = frame.label.to_numpy(dtype=int)
            predictions = frame.anchor_prediction.to_numpy(dtype=int)
            positives = int(labels.sum())
            negatives = int(len(labels) - positives)
            if positives == 0 or negatives == 0:
                continue
            tp = int(((labels == 1) & (predictions == 1)).sum())
            fp = int(((labels == 0) & (predictions == 1)).sum())
            fn = int(((labels == 1) & (predictions == 0)).sum())
            tn = int(((labels == 0) & (predictions == 0)).sum())
            metrics = run_metrics.loc[(group, dataset, seed)]
            safe_lower = tp * tn / (positives * negatives)
            safe_upper = 1.0 - fn * fp / (positives * negatives)
            opportunity = max(float(safe_upper - metrics.anchor_auc), 0.0)
            gain = float(metrics.delta_auc)
            rows.append(
                {
                    "target_group": group,
                    "target_dataset": dataset,
                    "split_seed": seed,
                    "safe_auc_lower": safe_lower,
                    "safe_auc_upper": safe_upper,
                    "anchor_auc": float(metrics.anchor_auc),
                    "dart_auc": float(metrics.dart_auc),
                    "safe_opportunity": opportunity,
                    "captured_auc_gain": gain,
                    "captured_fraction": gain / opportunity if opportunity > 1e-12 else np.nan,
                    "anchor_safe_regret": float(safe_upper - metrics.anchor_auc),
                    "dart_safe_regret": float(safe_upper - metrics.dart_auc),
                }
            )
    runs = pd.DataFrame(rows)
    return runs.groupby(["target_group", "target_dataset"], as_index=False).mean(
        numeric_only=True
    )


def paired_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    nonzero = values[np.abs(values) > 1e-15]
    test = wilcoxon(nonzero, alternative="two-sided") if len(nonzero) else None
    rng = np.random.RandomState(20260808)
    draws = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "wins": int((values > 1e-12).sum()),
        "ties": int((np.abs(values) <= 1e-12).sum()),
        "losses": int((values < -1e-12).sum()),
        "bootstrap_ci": [float(value) for value in np.quantile(draws, [0.025, 0.975])],
        "wilcoxon_p_two_sided": float(test.pvalue) if test else 1.0,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    original_sources, original_source_summary = source_audit(ORIGINAL, "release_only_exclusion")
    excluded_sources, excluded_source_summary = source_audit(EXCLUDED, "product_line_exclusion")
    if excluded_source_summary["same_product_line_source_rows"] != 0:
        raise ValueError("Product-line-excluded run still contains same-line sources")

    original_targets, original_summary = protocol_summary(ORIGINAL, "release_only_exclusion")
    excluded_targets, excluded_summary = protocol_summary(EXCLUDED, "product_line_exclusion")
    summaries = pd.concat([original_summary, excluded_summary], ignore_index=True)
    target_comparison = original_targets.merge(
        excluded_targets,
        on=["target_group", "target_dataset"],
        suffixes=("_release_only", "_product_line_excluded"),
        validate="one_to_one",
    )
    opportunity = safe_opportunity()

    statistics = {
        "source_audit": {
            "release_only_exclusion": original_source_summary,
            "product_line_exclusion": excluded_source_summary,
        },
        "product_line_excluded_dart_vs_anchor": {
            "auc": paired_summary(excluded_targets.delta_auc.to_numpy(dtype=float)),
            "auc_pr": paired_summary(excluded_targets.delta_auc_pr.to_numpy(dtype=float)),
        },
        "protocol_change_product_line_excluded_minus_release_only": {
            "dart_auc": paired_summary(
                (
                    target_comparison.dart_auc_product_line_excluded
                    - target_comparison.dart_auc_release_only
                ).to_numpy(dtype=float)
            ),
            "dart_auc_pr": paired_summary(
                (
                    target_comparison.dart_auc_pr_product_line_excluded
                    - target_comparison.dart_auc_pr_release_only
                ).to_numpy(dtype=float)
            ),
        },
        "safe_opportunity": {
            "targets": int(len(opportunity)),
            "mean_safe_opportunity": float(opportunity.safe_opportunity.mean()),
            "median_safe_opportunity": float(opportunity.safe_opportunity.median()),
            "mean_captured_auc_gain": float(opportunity.captured_auc_gain.mean()),
            "opportunity_weighted_captured_fraction": float(
                opportunity.captured_auc_gain.sum() / opportunity.safe_opportunity.sum()
            ),
            "median_target_captured_fraction": float(
                opportunity.captured_fraction.replace([np.inf, -np.inf], np.nan).median()
            ),
            "targets_with_positive_gain": int((opportunity.captured_auc_gain > 1e-12).sum()),
        },
    }

    pd.concat([original_sources, excluded_sources], ignore_index=True).to_csv(
        OUTPUT / "source_audit_target_seed.csv", index=False
    )
    summaries.to_csv(OUTPUT / "protocol_summary.csv", index=False)
    target_comparison.to_csv(OUTPUT / "target_protocol_comparison.csv", index=False)
    opportunity.to_csv(OUTPUT / "safe_opportunity_target_means.csv", index=False)
    (OUTPUT / "statistics.json").write_text(
        json.dumps(statistics, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )

    report = [
        "# Product-Line Exclusion and Safe-Opportunity Analysis",
        "",
        "## Source audit",
        "",
        f"- Release-only protocol: {original_source_summary['same_product_line_source_rows']} of {original_source_summary['source_rows']} selected source rows came from the target product line; {original_source_summary['target_seed_pairs_with_same_product_line_source']} of {original_source_summary['target_seed_pairs']} target-seed pairs used at least one such source.",
        f"- Product-line-excluded protocol: {excluded_source_summary['same_product_line_source_rows']} same-line source rows across {excluded_source_summary['source_rows']} selections.",
        "",
        "## Protocol means",
        "",
        summaries.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Product-line-excluded DART versus anchor",
        "",
        "```json",
        json.dumps(statistics["product_line_excluded_dart_vs_anchor"], indent=2, sort_keys=True),
        "```",
        "",
        "## Safe opportunity",
        "",
        "```json",
        json.dumps(statistics["safe_opportunity"], indent=2, sort_keys=True),
        "```",
        "",
    ]
    (OUTPUT / "REPORT.md").write_text("\n".join(report), encoding="ascii")
    print(json.dumps(statistics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
