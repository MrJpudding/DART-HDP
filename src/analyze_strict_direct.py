from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "results" / "strict_label_free_gpu"
OUTPUT = ROOT / "results" / "ccfa_completion" / "strict_direct_10seed"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_REPLICATES = 10000


def bootstrap_ci(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    samples = rng.choice(values, size=(BOOTSTRAP_REPLICATES, len(values)), replace=True).mean(axis=1)
    return [float(value) for value in np.quantile(samples, [0.025, 0.975])]


def rank_biserial(values):
    values = np.asarray(values, dtype=float)
    values = values[np.abs(values) > 1e-15]
    if not len(values):
        return 0.0
    ranks = rankdata(np.abs(values), method="average")
    return float((ranks[values > 0].sum() - ranks[values < 0].sum()) / ranks.sum())


def product_line(group, dataset):
    dataset = str(dataset)
    if group == "PROMISE":
        return "PROMISE/" + ("xerces" if dataset == "xerces-init" else dataset.split("-", 1)[0])
    return str(group) + "/" + dataset


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    modules = pd.concat(
        [pd.read_csv(INPUT / f"seed{seed}" / "module_predictions.csv.gz") for seed in SEEDS],
        ignore_index=True,
    )
    rows = []
    for key, frame in modules.groupby(["target_group", "target_dataset", "split_seed"], sort=True):
        labels = frame.label.to_numpy(int)
        for method, column in (("anchor", "anchor_score"), ("dice_only", "dice_score"), ("dart_w075", "dart_score")):
            score = frame[column].to_numpy(float)
            rows.append({
                "target_group": key[0], "target_dataset": key[1], "split_seed": int(key[2]), "method": method,
                "auc": float(roc_auc_score(labels, score)),
                "auc_pr": float(average_precision_score(labels, score)),
            })
    runs = pd.DataFrame(rows)
    targets = runs.groupby(["target_group", "target_dataset", "method"], as_index=False)[["auc", "auc_pr"]].mean()
    targets["product_line"] = [product_line(g, d) for g, d in zip(targets.target_group, targets.target_dataset)]
    summary = targets.groupby("method", as_index=False)[["auc", "auc_pr"]].mean()

    comparisons = []
    for reference in ("anchor", "dice_only"):
        base = targets[targets.method == reference].set_index(["target_group", "target_dataset"])
        for method in sorted(set(targets.method) - {reference}):
            candidate = targets[targets.method == method].set_index(["target_group", "target_dataset"])
            for metric in ("auc", "auc_pr"):
                values = (candidate[metric] - base[metric]).to_numpy(float)
                nonzero = values[np.abs(values) > 1e-15]
                test = wilcoxon(nonzero, alternative="two-sided") if len(nonzero) else None
                lower, upper = bootstrap_ci(values)
                comparisons.append({
                    "method": method, "reference": reference, "metric": metric,
                    "mean_delta": float(values.mean()), "median_delta": float(np.median(values)),
                    "wins": int((values > 1e-12).sum()), "ties": int((np.abs(values) <= 1e-12).sum()), "losses": int((values < -1e-12).sum()),
                    "bootstrap_ci_lower": lower, "bootstrap_ci_upper": upper,
                    "wilcoxon_p_two_sided": float(test.pvalue) if test else 1.0,
                    "paired_rank_biserial": rank_biserial(values),
                })
    comparisons = pd.DataFrame(comparisons)
    dart_vs_dice = comparisons[(comparisons.method == "dart_w075") & (comparisons.reference == "dice_only")]
    decision = {
        "run_count": int(len(runs)), "target_count": 68, "seed_count": 10,
        "strict_dice_scores_complete": bool(modules.dice_score.notna().all()),
        "dart_auc_retains_dice": bool(float(dart_vs_dice[dart_vs_dice.metric == "auc"].mean_delta.iloc[0]) >= -0.003),
        "dart_auc_pr_retains_dice": bool(float(dart_vs_dice[dart_vs_dice.metric == "auc_pr"].mean_delta.iloc[0]) >= -0.005),
    }
    decision["strict_direct_gate_passed"] = bool(decision["strict_dice_scores_complete"] and decision["dart_auc_retains_dice"] and decision["dart_auc_pr_retains_dice"])
    runs.to_csv(OUTPUT / "run_metrics.csv", index=False)
    targets.to_csv(OUTPUT / "target_means.csv", index=False)
    summary.to_csv(OUTPUT / "method_summary.csv", index=False)
    comparisons.to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(summary.to_string(index=False))
    print(comparisons.to_string(index=False))
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
