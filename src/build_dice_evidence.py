from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


MIST_ROOT = Path(r"C:\Users\11745\Desktop\MIST-HDP-Research-20260805")
PRISM_ROOT = Path(r"C:\Users\11745\Desktop\PRISM-HDP-Research-20260805")
for source_root in [MIST_ROOT / "src", PRISM_ROOT / "src"]:
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from run_mist_deepsets import (  # noqa: E402
    pad_token_sets,
    predict_model,
    project_class_weights,
    train_model,
    fit_token_reference,
    transform_tokens,
)
from run_prism_pilot import STRUCTURE_WEIGHTS, robust_hypothesis_aggregate  # noqa: E402
from run_prism_round2 import fit_predict_source_calibrated  # noqa: E402


EXPERIMENT = Path(
    r"C:\Users\11745\Documents\Codex\2026-07-28\outputs-project7-resume-prompt-md"
    r"\work\tac_tbts_experiment"
)
PROCESSED = EXPERIMENT / "data_ccfa_scope"
SOURCE_ARCHIVE = EXPERIMENT / "data_expanded"
DEVELOPMENT = Path(r"C:\Users\11745\Desktop\project7\processed")
SELECTED = (
    EXPERIMENT
    / "positive_tail_tg_fusion_ood_gate_confirm_10seed"
    / "expanded_unsupervised_selected_top3.csv"
)
BASELINE = (
    EXPERIMENT
    / "final_statistical_suite_ccfa_scope_with_ksete_py_10seed"
    / "final_combined_run_metrics_ccfa_scope_with_ksete_py.csv"
)
OUTPUT = Path("results/seed42_confirmation")
SEED = 42
MAD_FACTOR = 1.4826
SCALE_FLOOR = 0.001
OTSU_BINS = 64


def load_datasets(root: Path, token_groups: set[str]) -> list[dict]:
    datasets = []
    for path in sorted((root / "normalized").rglob("*.csv")):
        frame = pd.read_csv(path)
        features = frame.drop(columns=["label"])
        tokens = None
        if path.parent.name in token_groups:
            references, context = fit_token_reference(features)
            tokens = transform_tokens(features, references, context)
        datasets.append(
            {
                "group": path.parent.name,
                "name": path.stem,
                "x": features,
                "y": frame.label.astype(int).to_numpy(),
                "tokens": tokens,
            }
        )
    return datasets


def development_keys(root: Path) -> set[tuple[str, str]]:
    return set(
        (path.parent.name, path.stem)
        for path in (root / "normalized").rglob("*.csv")
    )


def otsu_threshold(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    low = float(values.min())
    high = float(values.max())
    if high - low < 1e-12:
        return low
    counts, edges = np.histogram(values, bins=OTSU_BINS, range=(low, high))
    midpoints = (edges[:-1] + edges[1:]) / 2.0
    total = max(float(counts.sum()), 1.0)
    weight = np.cumsum(counts) / total
    mean = np.cumsum(counts * midpoints) / total
    denominator = weight * (1.0 - weight)
    between = np.full_like(denominator, -1.0, dtype=float)
    valid = denominator > 1e-12
    between[valid] = (
        (mean[-1] * weight[valid] - mean[valid]) ** 2 / denominator[valid]
    )
    return float(midpoints[int(np.argmax(between))])


def robust_margin(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    values = np.asarray(values, dtype=float)
    threshold = otsu_threshold(values)
    median = float(np.median(values))
    scale = max(
        MAD_FACTOR * float(np.median(np.abs(values - median))), SCALE_FLOOR
    )
    return (values - threshold) / scale, threshold, scale


def metric_row(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    predicted = score >= threshold
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "auc": float(roc_auc_score(y_true, score)),
        "auc_pr": float(average_precision_score(y_true, score)),
        "mcc": float(matthews_corrcoef(y_true, predicted)),
    }


def product_line(dataset: str) -> str:
    return str(dataset).split("-", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--source-archive", type=Path, default=SOURCE_ARCHIVE)
    parser.add_argument("--development", type=Path, default=DEVELOPMENT)
    parser.add_argument("--selected", type=Path, default=SELECTED)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--scope", choices=["additional", "all"], default="additional")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    dev_keys = development_keys(args.development)
    all_groups = {path.parent.name for path in (args.processed / "normalized").rglob("*.csv")}
    target_groups = {"PROMISE"} if args.scope == "additional" else all_groups
    token_groups = all_groups - target_groups if args.scope == "additional" else all_groups
    datasets = load_datasets(args.processed, token_groups)
    if len(datasets) != 68:
        raise ValueError("Expected the frozen 68-target scope")
    by_key = {(item["group"], item["name"]): item for item in datasets}
    source_datasets = load_datasets(args.source_archive, set())
    if len(source_datasets) != 75:
        raise ValueError("Expected the frozen 75-project source archive")
    source_by_key = {
        (item["group"], item["name"]): item for item in source_datasets
    }
    selected = pd.read_csv(args.selected)
    maximum_width = max(int(dataset["x"].shape[1]) for dataset in datasets)
    targets = datasets
    if args.scope == "additional":
        targets = [
            dataset
            for dataset in datasets
            if (dataset["group"], dataset["name"]) not in dev_keys
        ]
        if len(targets) != 35 or set(item["group"] for item in targets) != {"PROMISE"}:
            raise ValueError("Expected the frozen 35 additional PROMISE targets")

    group_models = {}
    for target_group in sorted(set(dataset["group"] for dataset in targets)):
        source_sets = []
        source_labels = []
        source_projects = []
        for source in datasets:
            if source["group"] == target_group:
                continue
            if source["tokens"] is None:
                raise ValueError("Missing tokens for a registered source group")
            source_sets.extend(source["tokens"])
            source_labels.extend(source["y"].tolist())
            source_projects.extend(
                [source["group"] + "/" + source["name"]] * len(source["y"])
            )
        train_tokens, train_mask = pad_token_sets(source_sets, maximum_width)
        labels = np.asarray(source_labels, dtype=np.int64)
        projects = np.asarray(source_projects, dtype=str)
        weights = project_class_weights(projects, labels)
        print("training set view for target_group={}".format(target_group), flush=True)
        group_models[target_group] = train_model(
            train_tokens, train_mask, labels, weights, args.seed
        )

    metric_rows = []
    prediction_rows = []
    diagnostic_rows = []
    for target_index, target in enumerate(targets, start=1):
        indices = np.arange(len(target["y"]))
        unique, counts = np.unique(target["y"], return_counts=True)
        stratify = target["y"] if len(unique) == 2 and counts.min() >= 2 else None
        adaptation, evaluation = train_test_split(
            indices,
            test_size=0.3,
            random_state=args.seed,
            stratify=stratify,
        )
        adaptation_frame = target["x"].iloc[adaptation]
        evaluation_frame = target["x"].iloc[evaluation]

        target_references, target_context = fit_token_reference(adaptation_frame)
        target_sets = transform_tokens(
            evaluation_frame, target_references, target_context
        )
        target_tokens, target_mask = pad_token_sets(target_sets, maximum_width)
        p_set = predict_model(
            group_models[target["group"]], target_tokens, target_mask, args.seed
        )

        source_rows = selected[
            (selected.target_group == target["group"])
            & (selected.target_dataset == target["name"])
        ].sort_values("conservative_rank").head(3)
        if len(source_rows) != 3:
            raise ValueError("Expected three frozen sources")
        relation_hypotheses = []
        relation_weights = []
        source_thresholds = []
        for source_row in source_rows.itertuples(index=False):
            source = source_by_key[
                (source_row.source_group, source_row.source_dataset)
            ]
            for structure_weight in STRUCTURE_WEIGHTS:
                probability, _objective, source_threshold, _scale = (
                    fit_predict_source_calibrated(
                        source["x"],
                        source["y"],
                        adaptation_frame,
                        evaluation_frame,
                        structure_weight,
                        args.seed,
                    )
                )
                relation_hypotheses.append(probability)
                relation_weights.append(
                    float(source_row.ensemble_weight) / len(STRUCTURE_WEIGHTS)
                )
                source_thresholds.append(source_threshold)
        relation_matrix = np.column_stack(relation_hypotheses)
        _relation_mean, p_relation, relation_uncertainty = (
            robust_hypothesis_aggregate(
                relation_matrix, np.asarray(relation_weights, dtype=float)
            )
        )

        set_margin, set_threshold, set_scale = robust_margin(p_set)
        relation_margin, relation_threshold, relation_scale = robust_margin(
            p_relation
        )
        fused_margin = 0.5 * set_margin + 0.5 * relation_margin
        fused_threshold = otsu_threshold(fused_margin)

        # Target labels enter only after every score and threshold above is fixed.
        y_true = target["y"][evaluation]
        row = {
            "target_group": target["group"],
            "target_dataset": target["name"],
            "split_seed": args.seed,
            "method": "dice_hdp",
            "is_additional_confirmation": (
                (target["group"], target["name"]) not in dev_keys
            ),
            "product_line": product_line(target["name"]),
        }
        row.update(metric_row(y_true, fused_margin, fused_threshold))
        metric_rows.append(row)
        diagnostic_rows.append(
            {
                "target_group": target["group"],
                "target_dataset": target["name"],
                "is_additional_confirmation": row["is_additional_confirmation"],
                "set_threshold": set_threshold,
                "set_scale": set_scale,
                "relation_threshold": relation_threshold,
                "relation_scale": relation_scale,
                "fused_threshold": fused_threshold,
                "mean_relation_uncertainty": float(
                    np.mean(relation_uncertainty)
                ),
                "mean_source_threshold": float(np.mean(source_thresholds)),
                "target_labels_used_before_final_metric": False,
            }
        )
        for position, row_id in enumerate(evaluation):
            prediction_rows.append(
                {
                    "target_group": target["group"],
                    "target_dataset": target["name"],
                    "split_seed": args.seed,
                    "target_row_id": int(row_id),
                    "row_position": int(position),
                    "p_set": float(p_set[position]),
                    "p_relation": float(p_relation[position]),
                    "fused_margin": float(fused_margin[position]),
                    "fused_threshold": fused_threshold,
                    "prediction": int(fused_margin[position] >= fused_threshold),
                    "y_true": int(y_true[position]),
                    "labels_joined_after_prediction": True,
                }
            )
        print(
            "[{}/{}] completed {}/{}".format(
                target_index, len(targets), target["group"], target["name"]
            ),
            flush=True,
        )

    dice = pd.DataFrame(metric_rows)
    baseline = pd.read_csv(args.baseline)
    baseline = baseline[
        (baseline.method == "full_ood_gated_ptt")
        & (baseline.split_seed == args.seed)
    ][
        [
            "target_group",
            "target_dataset",
            "balanced_accuracy",
            "auc",
            "auc_pr",
            "mcc",
        ]
    ].rename(
        columns={
            "balanced_accuracy": "baseline_balanced_accuracy",
            "auc": "baseline_auc",
            "auc_pr": "baseline_auc_pr",
            "mcc": "baseline_mcc",
        }
    )
    comparison = dice.merge(
        baseline, on=["target_group", "target_dataset"], how="left", validate="one_to_one"
    )
    if comparison.baseline_balanced_accuracy.isna().any():
        raise ValueError("Missing canonical baseline rows")
    for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc"):
        comparison["delta_{}".format(metric)] = (
            comparison[metric] - comparison["baseline_{}".format(metric)]
        )

    scope_rows = []
    scopes = [("additional_35", comparison)]
    if args.scope == "all":
        scopes = [
            ("all_68", comparison),
            (
                "additional_35",
                comparison[comparison.is_additional_confirmation].copy(),
            ),
            (
                "development_33",
                comparison[~comparison.is_additional_confirmation].copy(),
            ),
        ]
    for scope, frame in scopes:
        scope_rows.append(
            {
                "scope": scope,
                "target_count": int(len(frame)),
                **{
                    "dice_{}".format(metric): float(frame[metric].mean())
                    for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc")
                },
                **{
                    "baseline_{}".format(metric): float(
                        frame["baseline_{}".format(metric)].mean()
                    )
                    for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc")
                },
                **{
                    "delta_{}".format(metric): float(
                        frame["delta_{}".format(metric)].mean()
                    )
                    for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc")
                },
            }
        )
    scope_summary = pd.DataFrame(scope_rows)
    confirmation = comparison[comparison.is_additional_confirmation].copy()
    product = (
        confirmation.groupby("product_line", as_index=False)
        .agg(
            target_count=("target_dataset", "count"),
            mean_bacc_delta=("delta_balanced_accuracy", "mean"),
            positive_bacc_gain=(
                "delta_balanced_accuracy",
                lambda values: float(np.maximum(values, 0.0).sum()),
            ),
        )
    )
    positive_total = float(product.positive_bacc_gain.sum())
    max_product_fraction = (
        float(product.positive_bacc_gain.max() / positive_total)
        if positive_total > 0
        else 1.0
    )
    additional = scope_summary[scope_summary.scope == "additional_35"].iloc[0]
    decision = {
        "criterion_1_additional_bacc": bool(
            additional.delta_balanced_accuracy >= 0.005
        ),
        "criterion_2_additional_auc_pr": bool(additional.delta_auc_pr >= 0.010),
        "criterion_3_additional_auc_safe": bool(additional.delta_auc >= -0.005),
        "criterion_3_additional_mcc_safe": bool(additional.delta_mcc >= -0.005),
        "criterion_4_product_breadth": bool(
            (product.mean_bacc_delta >= -1e-12).sum() >= int(np.ceil(len(product) / 2.0))
        ),
        "criterion_5_product_concentration": bool(max_product_fraction <= 0.40),
        "max_product_positive_gain_fraction": max_product_fraction,
    }
    decision["additional_seed42_gate_passed"] = bool(
        all(value for key, value in decision.items() if key.startswith("criterion_"))
    )
    if args.scope == "all":
        all_scope = scope_summary[scope_summary.scope == "all_68"].iloc[0]
        decision["criterion_6_all68_positive"] = bool(
            all_scope.delta_balanced_accuracy > 0 and all_scope.delta_auc_pr > 0
        )
        decision["seed42_gate_passed"] = bool(
            decision["additional_seed42_gate_passed"]
            and decision["criterion_6_all68_positive"]
        )

    dice.to_csv(args.output / "dice_target_metrics.csv", index=False)
    comparison.to_csv(args.output / "dice_vs_baseline_target_comparison.csv", index=False)
    scope_summary.to_csv(args.output / "scope_summary.csv", index=False)
    product.to_csv(args.output / "additional_product_line_summary.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        args.output / "module_predictions.csv.gz", index=False
    )
    pd.DataFrame(diagnostic_rows).to_csv(
        args.output / "target_diagnostics.csv", index=False
    )
    with (args.output / "decision.json").open("w", encoding="ascii") as handle:
        json.dump(decision, handle, indent=2, sort_keys=True)
    manifest = {
        "development_target_count": len(dev_keys),
        "equal_view_weights": [0.5, 0.5],
        "mad_factor": MAD_FACTOR,
        "otsu_bins": OTSU_BINS,
        "scale_floor": SCALE_FLOOR,
        "seed": args.seed,
        "target_labels_used_by_method": False,
        "evaluation_scope": args.scope,
        "evaluated_target_count": len(targets),
        "target_scope": len(datasets),
        "source_archive_count": len(source_datasets),
    }
    with (args.output / "manifest.json").open("w", encoding="ascii") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    print(scope_summary.to_string(index=False))
    print(product.to_string(index=False))
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
