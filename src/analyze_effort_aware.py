from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


ROOT = Path(__file__).resolve().parent.parent
DATA = Path(
    r"C:\Users\11745\Documents\Codex\2026-07-28"
    r"\outputs-project7-resume-prompt-md\work\tac_tbts_experiment"
    r"\data_ccfa_scope\normalized"
)
INPUT = ROOT / "results" / "dart_full68_10seed" / "module_predictions.csv.gz"
OUTPUT = ROOT / "results" / "ccfa_completion" / "effort_aware"
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260805


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DIRECT = load_module(
    "direct_baselines", ROOT / "src" / "evaluate_direct_baselines.py"
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def effort_column(group, columns):
    preferred = {
        "NASA": "LOC_TOTAL",
        "PROMISE": "loc",
        "SOFTLAB": "total_loc",
    }.get(group)
    return preferred if preferred in columns else None


def load_effort_lookup():
    rows = []
    coverage = []
    for path in sorted(DATA.rglob("*.csv")):
        group = path.parent.name
        dataset = path.stem
        frame = pd.read_csv(path)
        column = effort_column(group, frame.columns)
        coverage.append(
            {
                "target_group": group,
                "target_dataset": dataset,
                "effort_column": column or "",
                "rows": len(frame),
                "usable": bool(column),
            }
        )
        if not column:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
        invalid = ~np.isfinite(values) | (values <= 0.0)
        values[invalid] = 1.0
        for row_id, value in enumerate(values):
            rows.append(
                {
                    "target_group": group,
                    "target_dataset": dataset,
                    "target_row_id": int(row_id),
                    "effort": float(value),
                    "effort_column": column,
                    "effort_replaced_with_one": bool(invalid[row_id]),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def systems(frame):
    anchor = frame.anchor_score.to_numpy(float)
    transfer = frame.dice_score.to_numpy(float)
    prediction = frame.anchor_prediction.to_numpy(int)
    return {
        "anchor": anchor,
        "dice_only": transfer,
        "block_rank_avg_w050": DIRECT.block_rank_score(
            anchor, transfer, prediction, 0.5
        ),
        "dart_w075": frame.dart_score.to_numpy(float),
        "block_dice_w100": DIRECT.block_rank_score(
            anchor, transfer, prediction, 1.0
        ),
        "global_rank_w075": DIRECT.global_rank_score(anchor, transfer, 0.75),
    }


def curve_area(labels, effort, order):
    labels = labels[order].astype(float)
    effort = effort[order].astype(float)
    x = np.concatenate([[0.0], np.cumsum(effort) / effort.sum()])
    defects = float(labels.sum())
    y = np.concatenate(
        [[0.0], np.cumsum(labels) / defects if defects else np.zeros(len(labels))]
    )
    return float(np.trapz(y, x)), x, y


def recall_at_effort(labels, effort, order, budget=0.20):
    labels = labels[order].astype(int)
    effort = effort[order].astype(float)
    cumulative = np.cumsum(effort) / effort.sum()
    inspected = cumulative <= float(budget) + 1e-15
    if not inspected.any():
        inspected[0] = True
    defects = int(labels.sum())
    found = int(labels[inspected].sum())
    return (
        float(found / defects) if defects else 0.0,
        float(found / int(inspected.sum())),
        int(inspected.sum()),
    )


def effort_metrics(labels, effort, score, strategy):
    priority = np.asarray(score, dtype=float)
    if strategy == "density":
        priority = priority / np.maximum(effort, 1.0)
    order = np.argsort(-priority, kind="stable")
    area, _, _ = curve_area(labels, effort, order)
    optimal = np.lexsort((effort, -labels))
    worst = np.lexsort((-effort, labels))
    optimal_area, _, _ = curve_area(labels, effort, optimal)
    worst_area, _, _ = curve_area(labels, effort, worst)
    denominator = optimal_area - worst_area
    popt = (area - worst_area) / denominator if abs(denominator) > 1e-15 else 0.5
    recall20, precision20, inspected20 = recall_at_effort(
        labels, effort, order, 0.20
    )
    return {
        "popt": float(popt),
        "effort_curve_area": area,
        "recall_at_20_effort": recall20,
        "precision_at_20_effort": precision20,
        "modules_at_20_effort": float(inspected20),
    }


def bootstrap_ci(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    samples = rng.choice(
        values, size=(BOOTSTRAP_REPLICATES, len(values)), replace=True
    ).mean(axis=1)
    return tuple(float(value) for value in np.quantile(samples, [0.025, 0.975]))


def paired_rank_biserial(delta):
    nonzero = np.asarray(delta, dtype=float)
    nonzero = nonzero[np.abs(nonzero) > 1e-15]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def compare(targets, method, reference, strategy):
    metrics = (
        "popt",
        "effort_curve_area",
        "recall_at_20_effort",
        "precision_at_20_effort",
    )
    subset = targets[targets.strategy == strategy]
    left = subset[subset.method == method].set_index(
        ["target_group", "target_dataset"]
    )
    right = subset[subset.method == reference].set_index(
        ["target_group", "target_dataset"]
    )
    rows = []
    for metric in metrics:
        delta = (left[metric] - right[metric]).to_numpy(float)
        lower, upper = bootstrap_ci(delta)
        nonzero = delta[np.abs(delta) > 1e-15]
        test = wilcoxon(nonzero, alternative="two-sided") if len(nonzero) else None
        rows.append(
            {
                "method": method,
                "reference": reference,
                "strategy": strategy,
                "metric": metric,
                "mean_improvement": float(delta.mean()),
                "median_improvement": float(np.median(delta)),
                "wins": int((delta > 1e-12).sum()),
                "ties": int((np.abs(delta) <= 1e-12).sum()),
                "losses": int((delta < -1e-12).sum()),
                "bootstrap_ci_lower": lower,
                "bootstrap_ci_upper": upper,
                "wilcoxon_p_two_sided": float(test.pvalue) if test else 1.0,
                "paired_rank_biserial": paired_rank_biserial(delta),
            }
        )
    return rows


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions = DIRECT.load_predictions()
    lookup, coverage = load_effort_lookup()
    predictions = predictions.merge(
        lookup,
        on=["target_group", "target_dataset", "target_row_id"],
        how="inner",
        validate="many_to_one",
    )
    target_count = predictions[
        ["target_group", "target_dataset"]
    ].drop_duplicates().shape[0]
    if target_count != 60:
        raise ValueError("Expected LOC coverage for 60 targets")

    rows = []
    for key, frame in predictions.groupby(
        ["target_group", "target_dataset", "split_seed"], sort=True
    ):
        labels = frame.label.to_numpy(int)
        effort = frame.effort.to_numpy(float)
        for method, score in systems(frame).items():
            for strategy in ("score", "density"):
                row = dict(zip(("target_group", "target_dataset", "split_seed"), key))
                row.update({"method": method, "strategy": strategy})
                row.update(effort_metrics(labels, effort, score, strategy))
                rows.append(row)
    runs = pd.DataFrame(rows)
    metric_columns = [
        "popt",
        "effort_curve_area",
        "recall_at_20_effort",
        "precision_at_20_effort",
        "modules_at_20_effort",
    ]
    targets = runs.groupby(
        ["target_group", "target_dataset", "method", "strategy"], as_index=False
    )[metric_columns].mean()
    summary = targets.groupby(["method", "strategy"], as_index=False)[
        metric_columns
    ].mean()

    comparison_rows = []
    for strategy in ("score", "density"):
        for reference in ("anchor", "dice_only", "block_rank_avg_w050"):
            comparison_rows.extend(compare(targets, "dart_w075", reference, strategy))
    comparisons = pd.DataFrame(comparison_rows)
    dart_anchor = comparisons[
        (comparisons.method == "dart_w075")
        & (comparisons.reference == "anchor")
    ]
    supported = dart_anchor[
        (dart_anchor.metric.isin(["popt", "recall_at_20_effort"]))
        & (dart_anchor.mean_improvement > 0.0)
        & (dart_anchor.bootstrap_ci_lower > 0.0)
        & (dart_anchor.wilcoxon_p_two_sided < 0.05)
    ]
    decision = {
        "target_count_with_loc": int(target_count),
        "run_count": int(len(runs)),
        "criterion_effort_metric_supported": bool(len(supported) > 0),
        "supported_rows": supported[
            ["strategy", "metric", "mean_improvement", "bootstrap_ci_lower", "bootstrap_ci_upper", "wilcoxon_p_two_sided"]
        ].to_dict(orient="records"),
        "invalid_effort_values_replaced": int(
            lookup.effort_replaced_with_one.sum()
        ),
    }
    runs.to_csv(OUTPUT / "run_metrics.csv", index=False)
    targets.to_csv(OUTPUT / "target_means.csv", index=False)
    summary.to_csv(OUTPUT / "method_summary.csv", index=False)
    comparisons.to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    coverage.to_csv(OUTPUT / "loc_coverage.csv", index=False)
    (OUTPUT / "decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "prediction_sha256": sha256_file(INPUT),
                "target_count": int(target_count),
                "seed_count": int(runs.split_seed.nunique()),
                "strategies": ["score", "density"],
                "loc_columns": {
                    "NASA": "LOC_TOTAL",
                    "PROMISE": "loc",
                    "SOFTLAB": "total_loc",
                },
                "nonpositive_or_missing_effort_policy": "replace with one LOC",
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

