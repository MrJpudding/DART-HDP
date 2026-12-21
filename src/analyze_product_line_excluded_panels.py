from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


ROOT = Path(__file__).resolve().parent.parent
TARGETS = (
    ROOT
    / "results"
    / "ccfa_completion"
    / "strict_product_line_excluded_10seed"
    / "target_means.csv"
)
DEVELOPMENT = (
    ROOT
    / "results"
    / "dart_seed42_and_external"
    / "development_weight_targets.csv"
)
OPPORTUNITY = (
    ROOT
    / "results"
    / "ccfa_completion"
    / "product_line_exclusion_analysis"
    / "safe_opportunity_target_means.csv"
)
OUTPUT = (
    ROOT
    / "results"
    / "ccfa_completion"
    / "product_line_excluded_panel_analysis"
)
BOOTSTRAP_SEED = 20260808
BOOTSTRAP_REPLICATES = 10000


def bootstrap_ci(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    draws = rng.choice(
        values,
        size=(BOOTSTRAP_REPLICATES, len(values)),
        replace=True,
    ).mean(axis=1)
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def rank_biserial(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.abs(values) > 1e-15]
    if not len(values):
        return 0.0
    ranks = rankdata(np.abs(values), method="average")
    return float(
        (ranks[values > 0].sum() - ranks[values < 0].sum()) / ranks.sum()
    )


def metric_summary(frame: pd.DataFrame, metric: str) -> dict[str, object]:
    values = frame[metric].to_numpy(dtype=float)
    nonzero = values[np.abs(values) > 1e-15]
    test = wilcoxon(nonzero, alternative="two-sided") if len(nonzero) else None
    product_values = (
        frame.groupby("product_line", as_index=False)[metric]
        .mean()[metric]
        .to_numpy(dtype=float)
    )
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "target_bootstrap_ci": bootstrap_ci(values),
        "product_line_bootstrap_ci": bootstrap_ci(product_values),
        "wins": int((values > 1e-12).sum()),
        "ties": int((np.abs(values) <= 1e-12).sum()),
        "losses": int((values < -1e-12).sum()),
        "wilcoxon_p_two_sided": float(test.pvalue) if test else 1.0,
        "paired_rank_biserial": rank_biserial(values),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    targets = pd.read_csv(TARGETS)
    development_rows = pd.read_csv(DEVELOPMENT)
    development_keys = set(
        zip(development_rows.target_group, development_rows.target_dataset)
    )
    target_keys = set(zip(targets.target_group, targets.target_dataset))
    confirmation_keys = target_keys - development_keys
    if len(development_keys) != 33 or len(confirmation_keys) != 35:
        raise ValueError("Expected the frozen 33-development/35-confirmation split")

    targets["panel"] = [
        "development_33" if (group, dataset) in development_keys else "confirmation_35"
        for group, dataset in zip(targets.target_group, targets.target_dataset)
    ]
    opportunity = pd.read_csv(OPPORTUNITY)[
        [
            "target_group",
            "target_dataset",
            "safe_opportunity",
            "captured_auc_gain",
            "captured_fraction",
        ]
    ]
    targets = targets.merge(
        opportunity,
        on=["target_group", "target_dataset"],
        how="left",
        validate="one_to_one",
    )

    report: dict[str, object] = {}
    for panel, frame in targets.groupby("panel", sort=True):
        report[panel] = {
            "targets": int(len(frame)),
            "product_lines": int(frame.product_line.nunique()),
            "anchor_auc": float(frame.anchor_auc.mean()),
            "dart_auc": float(frame.dart_auc.mean()),
            "anchor_auc_pr": float(frame.anchor_auc_pr.mean()),
            "dart_auc_pr": float(frame.dart_auc_pr.mean()),
            "delta_auc": metric_summary(frame, "delta_auc"),
            "delta_auc_pr": metric_summary(frame, "delta_auc_pr"),
            "mean_safe_opportunity": float(frame.safe_opportunity.mean()),
            "mean_captured_auc_gain": float(frame.captured_auc_gain.mean()),
            "opportunity_weighted_captured_fraction": float(
                frame.captured_auc_gain.sum() / frame.safe_opportunity.sum()
            ),
            "median_target_captured_fraction": float(
                frame.captured_fraction.median()
            ),
        }

    targets.to_csv(OUTPUT / "target_panels.csv", index=False)
    (OUTPUT / "statistics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
