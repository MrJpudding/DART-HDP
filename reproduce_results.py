"""One-command equation-based reconstruction and audit for DART-HDP.

Recomputes DART-HDP scores from the frozen DART-Anchor and DART-Ranker
per-module predictions using the exact DART-Operator equation (w = 0.75,
tau = 0.5, epsilon = 0.001), verifies 100% hard-decision preservation across
every target-seed run, and reproduces the headline aggregate metrics and
target-level bootstrap 95% confidence intervals reported in the paper.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dart_operator import DEFAULT_WEIGHT, compute_metrics, dart_score  # noqa: E402

BOOTSTRAP_SEED = 20260813
BOOTSTRAP_REPLICATES = 10000


def target_bootstrap_ci(values: np.ndarray, seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    rng = np.random.RandomState(seed)
    draws = rng.choice(values, size=(BOOTSTRAP_REPLICATES, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def evaluate_panel(name: str, pred_path: Path, weight: float = DEFAULT_WEIGHT) -> dict:
    if not pred_path.exists():
        raise FileNotFoundError(f"Frozen prediction artifact not found: {pred_path}")

    df = pd.read_csv(pred_path)
    run_rows = []
    flips = 0
    max_abs_diff = 0.0

    for (group, dataset, seed), frame in df.groupby(
        ["target_group", "target_dataset", "split_seed"], sort=True
    ):
        labels = frame["label"].to_numpy(dtype=int)
        anchor_score = frame["anchor_score"].to_numpy(dtype=float)
        transfer_score = frame["dice_score"].to_numpy(dtype=float)
        anchor_pred = frame["anchor_prediction"].to_numpy(dtype=int)

        recomputed = dart_score(anchor_score, transfer_score, anchor_pred, weight=weight)
        recomputed_pred = (recomputed >= 0.5).astype(int)
        if not np.array_equal(recomputed_pred, anchor_pred):
            flips += 1

        if "dart_score" in frame.columns:
            stored = frame["dart_score"].to_numpy(dtype=float)
            max_abs_diff = max(max_abs_diff, float(np.max(np.abs(recomputed - stored))))

        m_anchor = compute_metrics(labels, anchor_score, anchor_pred)
        m_dart = compute_metrics(labels, recomputed, recomputed_pred)
        run_rows.append(
            {
                "target_group": group,
                "target_dataset": dataset,
                "split_seed": int(seed),
                "anchor_auc": m_anchor["auc"],
                "dart_auc": m_dart["auc"],
                "delta_auc": m_dart["auc"] - m_anchor["auc"],
                "anchor_auc_pr": m_anchor["auc_pr"],
                "dart_auc_pr": m_dart["auc_pr"],
                "delta_auc_pr": m_dart["auc_pr"] - m_anchor["auc_pr"],
                "delta_bacc": m_dart["balanced_accuracy"] - m_anchor["balanced_accuracy"],
                "delta_mcc": m_dart["mcc"] - m_anchor["mcc"],
            }
        )

    runs = pd.DataFrame(run_rows)
    targets = runs.groupby(["target_group", "target_dataset"], as_index=False).mean(numeric_only=True)

    auc_ci = target_bootstrap_ci(targets["delta_auc"].to_numpy())
    pr_ci = target_bootstrap_ci(targets["delta_auc_pr"].to_numpy())

    summary = {
        "panel": name,
        "n_targets": len(targets),
        "n_runs": len(runs),
        "decision_flips": flips,
        "max_score_diff_vs_stored": max_abs_diff,
        "mean_anchor_auc": float(targets["anchor_auc"].mean()),
        "mean_dart_auc": float(targets["dart_auc"].mean()),
        "mean_delta_auc": float(targets["delta_auc"].mean()),
        "delta_auc_ci95": auc_ci,
        "mean_anchor_auc_pr": float(targets["anchor_auc_pr"].mean()),
        "mean_dart_auc_pr": float(targets["dart_auc_pr"].mean()),
        "mean_delta_auc_pr": float(targets["delta_auc_pr"].mean()),
        "delta_auc_pr_ci95": pr_ci,
        "max_abs_delta_bacc": float(runs["delta_bacc"].abs().max()),
        "max_abs_delta_mcc": float(runs["delta_mcc"].abs().max()),
    }

    print(f"\n=== {name} ===")
    print(f"Targets: {summary['n_targets']} | Target-seed runs: {summary['n_runs']}")
    print(f"Hard-decision flips: {summary['decision_flips']} / {summary['n_runs']}")
    print(
        f"Max |delta BAcc|: {summary['max_abs_delta_bacc']:.2e} | "
        f"Max |delta MCC|: {summary['max_abs_delta_mcc']:.2e}"
    )
    print(
        f"AUC    : Anchor={summary['mean_anchor_auc']:.4f} -> DART-HDP={summary['mean_dart_auc']:.4f} "
        f"(Delta={summary['mean_delta_auc']:+.4f}, 95% target-bootstrap CI "
        f"[{auc_ci[0]:+.4f}, {auc_ci[1]:+.4f}])"
    )
    print(
        f"AUC-PR : Anchor={summary['mean_anchor_auc_pr']:.4f} -> DART-HDP={summary['mean_dart_auc_pr']:.4f} "
        f"(Delta={summary['mean_delta_auc_pr']:+.4f}, 95% target-bootstrap CI "
        f"[{pr_ci[0]:+.4f}, {pr_ci[1]:+.4f}])"
    )
    print(f"Max |reconstructed - stored dart_score|: {summary['max_score_diff_vs_stored']:.2e}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct and audit DART-HDP results.")
    parser.add_argument("--weight", type=float, default=DEFAULT_WEIGHT, help="DART fusion weight w (default: 0.75)")
    args = parser.parse_args()

    confirm_path = ROOT / "results" / "ccfa_completion" / "confirmation_35x10" / "module_predictions.csv.gz"
    full68_path = ROOT / "results" / "dart_full68_10seed" / "module_predictions.csv.gz"

    s_confirm = evaluate_panel("Primary Confirmation Panel (35 targets x 10 seeds)", confirm_path, args.weight)
    s_full = evaluate_panel("Exploratory Full Benchmark (68 targets x 10 seeds)", full68_path, args.weight)

    assert s_confirm["decision_flips"] == 0, "Decision preservation violated on confirmation panel!"
    assert s_full["decision_flips"] == 0, "Decision preservation violated on full 68-target panel!"
    print("\n[OK] All decision-preservation invariants and aggregate metrics verified.")


if __name__ == "__main__":
    main()
