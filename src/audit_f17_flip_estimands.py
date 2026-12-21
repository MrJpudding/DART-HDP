#!/usr/bin/env python3
"""Recompute F17 flip estimands and mutually exclusive categories."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "strict_product_line_excluded"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
OUT_JSON = ROOT / "reports" / "p0_audit_20260831" / "f17_flip_estimands_20260901.json"
OUT_MD = ROOT / "reports" / "p0_audit_20260831" / "f17_flip_estimands_20260901.md"


def load_predictions() -> pd.DataFrame:
    columns = [
        "target_group",
        "target_dataset",
        "dice_score",
        "dart_prediction",
        "label",
    ]
    frames = []
    for seed in SEEDS:
        frame = pd.read_csv(DATA / f"seed{seed}" / "module_predictions.csv.gz", usecols=columns)
        frame["seed"] = seed
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    data = load_predictions()
    unconstrained = (data["dice_score"].to_numpy() >= 0.5).astype(int)
    dart = data["dart_prediction"].to_numpy().astype(int)
    label = data["label"].to_numpy().astype(int)
    changed = unconstrained != dart

    def count(*masks: np.ndarray) -> int:
        selected = np.ones(len(data), dtype=bool)
        for mask in masks:
            selected = np.logical_and(selected, mask)
        return int(selected.sum())

    categories = {
        "fn_up": count(changed, label == 1, dart == 1, unconstrained == 0),
        "fp_down": count(changed, label == 0, dart == 1, unconstrained == 0),
        "fn_down": count(changed, label == 1, dart == 0, unconstrained == 1),
        "fp_up": count(changed, label == 0, dart == 0, unconstrained == 1),
    }

    target_rows = []
    for (group, target), frame in data.groupby(["target_group", "target_dataset"], sort=True):
        local_unconstrained = (frame["dice_score"].to_numpy() >= 0.5).astype(int)
        local_dart = frame["dart_prediction"].to_numpy().astype(int)
        target_rows.append(
            {
                "target_group": group,
                "target_dataset": target,
                "rows": len(frame),
                "flip_rate": float(np.mean(local_unconstrained != local_dart)),
            }
        )

    rates = np.array([row["flip_rate"] for row in target_rows])
    sizes = np.array([row["rows"] for row in target_rows])
    changed_rows = int(changed.sum())
    unchanged_rows = int(len(data) - changed_rows)
    payload = {
        "artifact": "strict_product_line_excluded/seed*/module_predictions.csv.gz",
        "seeds": list(SEEDS),
        "threshold_rule": "for each target-seed module row, unconstrained_prediction = int(dice_score >= 0.5)",
        "target_aggregation": "concatenate the ten seed-specific rows within each target; compute changed rows / rows; summarize the 68 target rates",
        "module_rows": len(data),
        "changed_rows": changed_rows,
        "unchanged_rows": unchanged_rows,
        "pooled_flip_rate": changed_rows / len(data),
        "target_rate_median": float(np.median(rates)),
        "target_rate_mean": float(np.mean(rates)),
        "target_rate_q1": float(np.percentile(rates, 25)),
        "target_rate_q3": float(np.percentile(rates, 75)),
        "target_rate_min": float(rates.min()),
        "target_rate_max": float(rates.max()),
        "categories": categories,
        "net_fn_unconstrained_minus_dart": categories["fn_up"] - categories["fn_down"],
        "net_fp_unconstrained_minus_dart": categories["fp_up"] - categories["fp_down"],
        "target_size_flip_pearson": float(pearsonr(sizes, rates).statistic),
        "target_size_flip_spearman": float(spearmanr(sizes, rates).statistic),
        "closure": {
            "categories_sum_to_changed": sum(categories.values()) == changed_rows,
            "changed_plus_unchanged_equals_rows": changed_rows + unchanged_rows == len(data),
        },
        "targets": target_rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# F17 flip estimands",
        "",
        f"- Rows: **{len(data):,}**",
        f"- Changed: **{changed_rows:,} ({100 * payload['pooled_flip_rate']:.2f}%)**",
        f"- Unchanged: **{unchanged_rows:,}**",
        f"- Target-equal median/mean: **{100 * payload['target_rate_median']:.2f}% / {100 * payload['target_rate_mean']:.2f}%**",
        f"- FN up / FP down / FN down / FP up: **{categories['fn_up']:,} / {categories['fp_down']:,} / {categories['fn_down']:,} / {categories['fp_up']:,}**",
        f"- Net FN / FP (unconstrained minus DART): **{payload['net_fn_unconstrained_minus_dart']:+,} / {payload['net_fp_unconstrained_minus_dart']:+,}**",
        "",
        "Each target-seed row is thresholded before aggregation. Scores are not averaged before thresholding, and no majority vote is used.",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "targets"}))


if __name__ == "__main__":
    main()
