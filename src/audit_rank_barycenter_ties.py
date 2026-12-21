#!/usr/bin/env python3
"""Audit ties in the registered DART rank barycenter without retraining."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "strict_product_line_excluded"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
WEIGHT = 0.75
OUT_JSON = ROOT / "reports" / "p0_audit_20260831" / "rank_barycenter_ties_20260901.json"
OUT_MD = ROOT / "reports" / "p0_audit_20260831" / "rank_barycenter_ties_20260901.md"


def load_predictions() -> pd.DataFrame:
    frames = []
    columns = [
        "target_group",
        "target_dataset",
        "anchor_score",
        "dice_score",
        "anchor_prediction",
    ]
    for seed in SEEDS:
        path = DATA / f"seed{seed}" / "module_predictions.csv.gz"
        frame = pd.read_csv(path, usecols=columns)
        frame["seed"] = seed
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def normalized_average_rank(values: np.ndarray) -> np.ndarray:
    if len(values) == 1:
        return np.array([0.5])
    return (rankdata(values, method="average") - 1.0) / (len(values) - 1.0)


def main() -> None:
    data = load_predictions()
    run_count = 0
    block_count = 0
    runs_with_tie = 0
    blocks_with_tie = 0
    rows_in_ties = 0
    max_tie_multiplicity = 1

    for _, run in data.groupby(["target_group", "target_dataset", "seed"], sort=False):
        run_count += 1
        run_has_tie = False
        for block in (0, 1):
            subset = run[run["anchor_prediction"].astype(int) == block]
            if subset.empty:
                continue
            block_count += 1
            anchor_rank = normalized_average_rank(subset["anchor_score"].to_numpy())
            transfer_rank = normalized_average_rank(subset["dice_score"].to_numpy())
            barycenter = (1.0 - WEIGHT) * anchor_rank + WEIGHT * transfer_rank
            _, counts = np.unique(barycenter, return_counts=True)
            non_singleton = counts[counts > 1]
            if len(non_singleton):
                run_has_tie = True
                blocks_with_tie += 1
                rows_in_ties += int(non_singleton.sum())
                max_tie_multiplicity = max(max_tie_multiplicity, int(non_singleton.max()))
        if run_has_tie:
            runs_with_tie += 1

    payload = {
        "artifact": "strict_product_line_excluded/seed*/module_predictions.csv.gz",
        "weight": WEIGHT,
        "seeds": list(SEEDS),
        "target_seed_runs": run_count,
        "blocks": block_count,
        "module_rows": len(data),
        "runs_with_any_barycenter_tie": runs_with_tie,
        "run_tie_rate": runs_with_tie / run_count,
        "blocks_with_barycenter_tie": blocks_with_tie,
        "block_tie_rate": blocks_with_tie / block_count,
        "rows_in_non_singleton_barycenter_ties": rows_in_ties,
        "row_tie_rate": rows_in_ties / len(data),
        "max_tie_multiplicity": max_tie_multiplicity,
        "tie_rule": "exact equality of rank-barycenter coordinates computed from average ranks",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Rank-barycenter tie audit",
        "",
        f"- Registered weight: `{WEIGHT}`",
        f"- Target-seed runs: **{run_count}**",
        f"- Blocks: **{block_count}**",
        f"- Module rows: **{len(data):,}**",
        f"- Runs with at least one tied barycenter: **{runs_with_tie}/{run_count} ({100 * payload['run_tie_rate']:.2f}%)**",
        f"- Blocks with a tied barycenter: **{blocks_with_tie}/{block_count} ({100 * payload['block_tie_rate']:.2f}%)**",
        f"- Rows in non-singleton tied barycenters: **{rows_in_ties:,}/{len(data):,} ({100 * payload['row_tie_rate']:.2f}%)**",
        f"- Maximum tie multiplicity: **{max_tie_multiplicity}**",
        "",
        "Ties are exact equalities of rank-barycenter coordinates after average-rank conversion. This audit does not retrain a model and does not use target labels.",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
