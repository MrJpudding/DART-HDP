from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "results" / "dart_full68_10seed" / "module_predictions.csv.gz"
EVIDENCE = ROOT / "results" / "evidence"
OUTPUT = ROOT / "results" / "ccfa_completion" / "direct_baselines"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260805


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rank01(values):
    return pd.Series(np.asarray(values, dtype=float)).rank(
        method="average", pct=True
    ).to_numpy(dtype=float)


def block_rank_score(anchor, transfer, prediction, weight):
    score = np.empty(len(prediction), dtype=float)
    for block in (0, 1):
        mask = prediction == block
        if not np.any(mask):
            continue
        combined = (1.0 - weight) * rank01(anchor[mask]) + weight * rank01(
            transfer[mask]
        )
        combined = rank01(combined)
        score[mask] = 0.499 * combined if block == 0 else 0.501 + 0.499 * combined
    if not np.array_equal((score >= 0.5).astype(int), prediction):
        raise ValueError("Block score changed the anchor prediction")
    return score


def global_rank_score(anchor, transfer, weight):
    return (1.0 - weight) * rank01(anchor) + weight * rank01(transfer)


def classification_metrics(labels, score, prediction):
    labels = np.asarray(labels, dtype=int)
    prediction = np.asarray(prediction, dtype=int)
    positives = labels == 1
    negatives = labels == 0
    recall = float(np.mean(prediction[positives] == 1)) if positives.any() else 0.0
    specificity = (
        float(np.mean(prediction[negatives] == 0)) if negatives.any() else 0.0
    )
    false_positive_rate = 1.0 - specificity
    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "auc": float(roc_auc_score(labels, score)),
        "auc_pr": float(average_precision_score(labels, score)),
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, prediction)),
        "gmean": float(np.sqrt(max(recall * specificity, 0.0))),
        "d2h": float(
            np.sqrt((1.0 - recall) ** 2 + false_positive_rate**2) / np.sqrt(2.0)
        ),
    }


def ranking_metrics(labels, score):
    labels = np.asarray(labels, dtype=int)
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    ranked = labels[order]
    discounts = 1.0 / np.log2(np.arange(len(labels), dtype=float) + 2.0)
    ideal = np.sort(labels)[::-1]
    ideal_dcg = float(np.sum(ideal * discounts))
    result = {
        "ndcg": float(np.sum(ranked * discounts) / ideal_dcg) if ideal_dcg else 0.0,
        "ifa": float(np.flatnonzero(ranked == 1)[0]) if np.any(ranked == 1) else float(len(ranked)),
    }
    defects = int(labels.sum())
    for fraction in (0.10, 0.20):
        count = min(len(labels), max(1, int(np.ceil(len(labels) * fraction))))
        found = int(ranked[:count].sum())
        suffix = str(int(fraction * 100))
        result["precision_at_" + suffix] = float(found / count)
        result["recall_at_" + suffix] = float(found / defects) if defects else 0.0
    return result


def product_line(group, dataset):
    dataset = str(dataset)
    if group == "PROMISE":
        return "PROMISE/" + ("xerces" if dataset == "xerces-init" else dataset.split("-", 1)[0])
    return str(group) + "/" + dataset


def bootstrap_ci(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    samples = rng.choice(
        values, size=(BOOTSTRAP_REPLICATES, len(values)), replace=True
    ).mean(axis=1)
    return tuple(float(value) for value in np.quantile(samples, [0.025, 0.975]))


def paired_rank_biserial(delta):
    delta = np.asarray(delta, dtype=float)
    nonzero = delta[np.abs(delta) > 1e-15]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def load_predictions():
    modules = pd.read_csv(INPUT)
    dice_parts = []
    for seed in SEEDS:
        path = EVIDENCE / ("dice_seed{}_all68".format(seed)) / "module_predictions.csv.gz"
        frame = pd.read_csv(path)[
            [
                "target_group",
                "target_dataset",
                "split_seed",
                "target_row_id",
                "prediction",
                "fused_threshold",
            ]
        ].rename(columns={"prediction": "dice_prediction"})
        dice_parts.append(frame)
    dice = pd.concat(dice_parts, ignore_index=True)
    merged = modules.merge(
        dice,
        on=["target_group", "target_dataset", "split_seed", "target_row_id"],
        how="left",
        validate="one_to_one",
    )
    if merged.dice_prediction.isna().any() or len(merged) != len(modules):
        raise ValueError("DICE prediction join is incomplete")
    return merged


def evaluate_run(frame):
    labels = frame.label.to_numpy(dtype=int)
    anchor = frame.anchor_score.to_numpy(dtype=float)
    transfer = frame.dice_score.to_numpy(dtype=float)
    anchor_prediction = frame.anchor_prediction.to_numpy(dtype=int)
    systems = {
        "anchor": (anchor, anchor_prediction),
        "dice_only": (transfer, frame.dice_prediction.to_numpy(dtype=int)),
        "block_anchor_w000": (
            block_rank_score(anchor, transfer, anchor_prediction, 0.0),
            anchor_prediction,
        ),
        "block_rank_avg_w050": (
            block_rank_score(anchor, transfer, anchor_prediction, 0.5),
            anchor_prediction,
        ),
        "dart_w075": (frame.dart_score.to_numpy(dtype=float), anchor_prediction),
        "block_dice_w100": (
            block_rank_score(anchor, transfer, anchor_prediction, 1.0),
            anchor_prediction,
        ),
    }
    for weight in (0.5, 0.75):
        score = global_rank_score(anchor, transfer, weight)
        systems["global_rank_w{:03d}".format(int(weight * 100))] = (
            score,
            (score >= 0.5).astype(int),
        )
    rows = []
    for method, (score, prediction) in systems.items():
        row = {
            "target_group": frame.target_group.iloc[0],
            "target_dataset": frame.target_dataset.iloc[0],
            "split_seed": int(frame.split_seed.iloc[0]),
            "method": method,
            "prediction_matches_anchor": bool(
                np.array_equal(prediction, anchor_prediction)
            ),
        }
        row.update(classification_metrics(labels, score, prediction))
        row.update(ranking_metrics(labels, score))
        rows.append(row)
    return rows


def comparison_rows(targets, reference):
    reference_frame = targets[targets.method == reference].set_index(
        ["target_group", "target_dataset"]
    )
    metrics = (
        "balanced_accuracy",
        "auc",
        "auc_pr",
        "f1",
        "mcc",
        "gmean",
        "d2h",
        "ndcg",
        "ifa",
        "precision_at_10",
        "recall_at_10",
        "precision_at_20",
        "recall_at_20",
    )
    rows = []
    for method in sorted(set(targets.method) - {reference}):
        candidate = targets[targets.method == method].set_index(
            ["target_group", "target_dataset"]
        )
        for metric in metrics:
            delta = candidate[metric] - reference_frame[metric]
            if metric in {"d2h", "ifa"}:
                delta = -delta
            values = delta.to_numpy(dtype=float)
            lower, upper = bootstrap_ci(values)
            nonzero = values[np.abs(values) > 1e-15]
            test = wilcoxon(nonzero, alternative="two-sided") if len(nonzero) else None
            rows.append(
                {
                    "method": method,
                    "reference": reference,
                    "metric": metric,
                    "mean_improvement": float(values.mean()),
                    "median_improvement": float(np.median(values)),
                    "wins": int((values > 1e-12).sum()),
                    "ties": int((np.abs(values) <= 1e-12).sum()),
                    "losses": int((values < -1e-12).sum()),
                    "bootstrap_ci_lower": lower,
                    "bootstrap_ci_upper": upper,
                    "wilcoxon_p_two_sided": float(test.pvalue) if test else 1.0,
                    "paired_rank_biserial": paired_rank_biserial(values),
                }
            )
    return rows


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions = load_predictions()
    run_rows = []
    for _, frame in predictions.groupby(
        ["target_group", "target_dataset", "split_seed"], sort=True
    ):
        run_rows.extend(evaluate_run(frame))
    runs = pd.DataFrame(run_rows)
    if len(runs) != 680 * 8:
        raise ValueError("Expected eight systems for 680 target-seed runs")

    metric_columns = [
        column
        for column in runs.columns
        if column
        not in {
            "target_group",
            "target_dataset",
            "split_seed",
            "method",
            "prediction_matches_anchor",
        }
    ]
    targets = runs.groupby(
        ["target_group", "target_dataset", "method"], as_index=False
    )[metric_columns].mean()
    targets["product_line"] = [
        product_line(group, dataset)
        for group, dataset in zip(targets.target_group, targets.target_dataset)
    ]
    summary = targets.groupby("method", as_index=False)[metric_columns].mean()
    comparisons = pd.DataFrame(
        comparison_rows(targets, "anchor")
        + comparison_rows(targets, "dice_only")
        + comparison_rows(targets, "block_rank_avg_w050")
        + comparison_rows(targets, "block_dice_w100")
    )

    product = targets.groupby(["product_line", "method"], as_index=False)[
        metric_columns
    ].mean()
    product_comparisons = pd.DataFrame(
        comparison_rows(
            product.assign(
                target_group=product.product_line,
                target_dataset=product.product_line,
            ),
            "anchor",
        )
    )

    dart = summary[summary.method == "dart_w075"].iloc[0]
    anchor = summary[summary.method == "anchor"].iloc[0]
    dice = summary[summary.method == "dice_only"].iloc[0]
    simple = summary[summary.method == "block_rank_avg_w050"].iloc[0]
    direct_gain = float(
        (dart.auc - simple.auc) + (dart.auc_pr - simple.auc_pr)
    )
    decision = {
        "criterion_1_hard_invariance": bool(
            runs.loc[runs.method == "dart_w075", "prediction_matches_anchor"].all()
        ),
        "criterion_2_anchor_auc_positive": bool(dart.auc > anchor.auc),
        "criterion_2_anchor_auc_pr_positive": bool(dart.auc_pr > anchor.auc_pr),
        "criterion_3_dice_auc_retention": bool(dart.auc >= dice.auc - 0.003),
        "criterion_3_dice_auc_pr_retention": bool(
            dart.auc_pr >= dice.auc_pr - 0.005
        ),
        "criterion_4_simple_combined_gain": bool(direct_gain >= 0.002),
        "direct_gain_auc_plus_auc_pr_vs_w050": direct_gain,
        "dart_minus_dice_auc": float(dart.auc - dice.auc),
        "dart_minus_dice_auc_pr": float(dart.auc_pr - dice.auc_pr),
    }
    decision["direct_baseline_gate_passed"] = bool(
        all(value for key, value in decision.items() if key.startswith("criterion_"))
    )

    runs.to_csv(OUTPUT / "run_metrics.csv", index=False)
    targets.to_csv(OUTPUT / "target_means.csv", index=False)
    summary.to_csv(OUTPUT / "method_summary.csv", index=False)
    comparisons.to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    product.to_csv(OUTPUT / "product_line_means.csv", index=False)
    product_comparisons.to_csv(
        OUTPUT / "product_line_paired_comparisons.csv", index=False
    )
    (OUTPUT / "decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "input_sha256": sha256_file(INPUT),
                "run_count": int(len(runs)),
                "target_count": 68,
                "product_line_count": int(product.product_line.nunique()),
                "seed_count": len(SEEDS),
                "systems": sorted(runs.method.unique().tolist()),
                "borda_equivalent_method": "block_rank_avg_w050",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )
    print(summary.to_string(index=False))
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
