from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "results" / "dart_full68_10seed" / "module_predictions.csv.gz"
OUTPUT = ROOT / "reports" / "operational_ranking"
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260805


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def top_fraction_count(size: int, fraction: float) -> int:
    return min(size, max(1, int(np.ceil(size * fraction))))


def ndcg(labels: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score, kind="stable")
    gains = labels[order].astype(float)
    discounts = 1.0 / np.log2(np.arange(len(labels), dtype=float) + 2.0)
    dcg = float(np.sum(gains * discounts))
    ideal = np.sort(labels.astype(float))[::-1]
    ideal_dcg = float(np.sum(ideal * discounts))
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def initial_false_alarms(labels: np.ndarray, score: np.ndarray) -> int:
    order = np.argsort(-score, kind="stable")
    ranked = labels[order]
    defect_positions = np.flatnonzero(ranked == 1)
    return int(defect_positions[0]) if len(defect_positions) else int(len(labels))


def ranking_metrics(labels: np.ndarray, score: np.ndarray) -> dict[str, float]:
    order = np.argsort(-score, kind="stable")
    ranked = labels[order].astype(int)
    defects = int(labels.sum())
    result = {
        "ndcg": ndcg(labels, score),
        "ifa": float(initial_false_alarms(labels, score)),
    }
    for fraction in (0.10, 0.20):
        count = top_fraction_count(len(labels), fraction)
        found = int(ranked[:count].sum())
        suffix = str(int(fraction * 100))
        result["precision_at_" + suffix] = float(found / count)
        result["recall_at_" + suffix] = float(found / defects) if defects else 0.0
    return result


def paired_rank_biserial(delta: np.ndarray) -> float:
    delta = np.asarray(delta, dtype=float)
    nonzero = delta[np.abs(delta) > 1e-15]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def bootstrap_ci(delta: np.ndarray) -> tuple[float, float]:
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    sampled = rng.choice(
        delta,
        size=(BOOTSTRAP_REPLICATES, len(delta)),
        replace=True,
    ).mean(axis=1)
    lower, upper = np.quantile(sampled, [0.025, 0.975])
    return float(lower), float(upper)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(INPUT)
    required = {
        "target_group",
        "target_dataset",
        "split_seed",
        "target_row_id",
        "anchor_score",
        "dart_score",
        "label",
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError("Missing prediction columns: {}".format(sorted(missing)))

    rows = []
    keys = ["target_group", "target_dataset", "split_seed"]
    for key, frame in predictions.groupby(keys, sort=True):
        labels = frame.label.to_numpy(int)
        row = dict(zip(keys, key))
        for method, column in (("anchor", "anchor_score"), ("dart", "dart_score")):
            metrics = ranking_metrics(labels, frame[column].to_numpy(float))
            for metric, value in metrics.items():
                row[method + "_" + metric] = value
        for metric in ("ndcg", "ifa", "precision_at_10", "recall_at_10", "precision_at_20", "recall_at_20"):
            raw_delta = row["dart_" + metric] - row["anchor_" + metric]
            row["delta_" + metric] = -raw_delta if metric == "ifa" else raw_delta
        rows.append(row)
    runs = pd.DataFrame(rows)
    if len(runs) != 680:
        raise ValueError("Expected 680 target-seed runs")

    metric_names = (
        "ndcg",
        "ifa",
        "precision_at_10",
        "recall_at_10",
        "precision_at_20",
        "recall_at_20",
    )
    target_columns = []
    for metric in metric_names:
        target_columns.extend(
            ["anchor_" + metric, "dart_" + metric, "delta_" + metric]
        )
    targets = runs.groupby(["target_group", "target_dataset"], as_index=False)[
        target_columns
    ].mean()

    summary_rows = []
    for metric in metric_names:
        delta = targets["delta_" + metric].to_numpy(float)
        lower, upper = bootstrap_ci(delta)
        nonzero = delta[np.abs(delta) > 1e-15]
        if len(nonzero):
            test = wilcoxon(nonzero, alternative="two-sided")
            statistic = float(test.statistic)
            p_value = float(test.pvalue)
        else:
            statistic = 0.0
            p_value = 1.0
        summary_rows.append(
            {
                "metric": metric,
                "delta_definition": "anchor_minus_dart" if metric == "ifa" else "dart_minus_anchor",
                "anchor_mean": float(targets["anchor_" + metric].mean()),
                "dart_mean": float(targets["dart_" + metric].mean()),
                "mean_improvement": float(delta.mean()),
                "median_improvement": float(np.median(delta)),
                "wins": int((delta > 1e-12).sum()),
                "ties": int((np.abs(delta) <= 1e-12).sum()),
                "losses": int((delta < -1e-12).sum()),
                "bootstrap_ci_lower": lower,
                "bootstrap_ci_upper": upper,
                "wilcoxon_statistic": statistic,
                "wilcoxon_p_two_sided": p_value,
                "paired_rank_biserial": paired_rank_biserial(delta),
            }
        )
    summary = pd.DataFrame(summary_rows)

    runs.to_csv(OUTPUT / "operational_ranking_run_metrics.csv", index=False)
    targets.to_csv(OUTPUT / "operational_ranking_target_means.csv", index=False)
    summary.to_csv(OUTPUT / "operational_ranking_statistics.csv", index=False)
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "input_sha256": sha256_file(INPUT),
                "run_count": int(len(runs)),
                "target_count": int(len(targets)),
                "seeds": sorted(runs.split_seed.astype(int).unique().tolist()),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "ifa_improvement_sign": "positive means fewer false alarms",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
