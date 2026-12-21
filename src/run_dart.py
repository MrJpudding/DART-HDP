from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent.parent
PACE_ROOT = ROOT.parent / "PACE-HDP-Research-20260805"
CORE_PATH = PACE_ROOT / "src" / "run_pace_stage1.py"
CORE = None
if CORE_PATH.exists():
    SPEC = importlib.util.spec_from_file_location("pace_core", str(CORE_PATH))
    CORE = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(CORE)

try:
    from dart_operator import rank01 as _rank01
except ImportError:
    from src.dart_operator import rank01 as _rank01

EXTERNAL = (
    ROOT.parent
    / "CARR-HDP-Research-20260805"
    / "results"
    / "external_15x10"
    / "module_predictions.csv.gz"
)
OUTPUT = ROOT / "results" / "dart_seed42_and_external"
WEIGHTS = (0.25, 0.50, 0.75, 1.00)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dart_score(anchor_score, transfer_score, anchor_prediction, weight):
    anchor_score = np.asarray(anchor_score, dtype=float)
    transfer_score = np.asarray(transfer_score, dtype=float)
    prediction = np.asarray(anchor_prediction, dtype=int)
    # P2/T11: fail-fast 输入校验（operator_contract.md §8 T11-1/2/3, §9 非法边界）
    if len(anchor_score) != len(transfer_score) or len(anchor_score) != len(prediction):
        raise ValueError("DART score input length mismatch (F-H2)")
    if not np.all(np.isfinite(anchor_score)) or not np.all(np.isfinite(transfer_score)):
        raise ValueError("DART score input must be finite (F-H1)")
    score = np.empty(len(prediction), dtype=float)
    for block in (0, 1):
        mask = prediction == block
        if not np.any(mask):
            continue
        anchor_rank = _rank01(anchor_score[mask])
        transfer_rank = _rank01(transfer_score[mask])
        refined = (1.0 - float(weight)) * anchor_rank + float(weight) * transfer_rank
        refined = _rank01(refined)
        if block == 0:
            score[mask] = 0.499 * refined
        else:
            score[mask] = 0.501 + 0.499 * refined
    if not np.array_equal((score >= 0.5).astype(int), prediction):
        raise ValueError("DART score changed the anchor decision partition")
    return score


def metrics(labels, score, prediction):
    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "auc": float(roc_auc_score(labels, score)),
        "auc_pr": float(average_precision_score(labels, score)),
        "mcc": float(matthews_corrcoef(labels, prediction)),
    }


def evaluate_target(frame, weight, transfer_column="dice_score"):
    labels = frame.label.to_numpy(int)
    anchor_prediction = frame.anchor_prediction.to_numpy(int)
    score = dart_score(
        frame.anchor_score.to_numpy(float),
        frame[transfer_column].to_numpy(float),
        anchor_prediction,
        weight,
    )
    anchor = metrics(labels, frame.anchor_score.to_numpy(float), anchor_prediction)
    dart = metrics(labels, score, anchor_prediction)
    row = {
        "target_group": frame.target_group.iloc[0],
        "target_dataset": frame.target_dataset.iloc[0],
        "split_seed": int(frame.split_seed.iloc[0]),
        "weight": float(weight),
    }
    for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc"):
        row["anchor_" + metric] = anchor[metric]
        row["dart_" + metric] = dart[metric]
        row["delta_" + metric] = dart[metric] - anchor[metric]
    return row, score


def candidate_table(module_by_key, dev_keys):
    target_rows = []
    family_rows = []
    summaries = []
    for weight in WEIGHTS:
        rows = []
        for key in sorted(dev_keys):
            row, _score = evaluate_target(module_by_key[key], weight)
            rows.append(row)
            target_rows.append(row)
        frame = pd.DataFrame(rows)
        family = (
            frame.groupby("target_group", as_index=False)
            .agg(
                mean_delta_auc=("delta_auc", "mean"),
                mean_delta_auc_pr=("delta_auc_pr", "mean"),
            )
        )
        nonnegative_auc_families = int((family.mean_delta_auc >= -1e-12).sum())
        nonnegative_auc_pr_families = int(
            (family.mean_delta_auc_pr >= -1e-12).sum()
        )
        summaries.append(
            {
                "weight": weight,
                "mean_delta_auc": float(frame.delta_auc.mean()),
                "mean_delta_auc_pr": float(frame.delta_auc_pr.mean()),
                "nonnegative_auc_families": nonnegative_auc_families,
                "nonnegative_auc_pr_families": nonnegative_auc_pr_families,
                "nonnegative_auc_targets": int((frame.delta_auc >= -1e-12).sum()),
                "nonnegative_auc_pr_targets": int(
                    (frame.delta_auc_pr >= -1e-12).sum()
                ),
            }
        )
        for family_row in family.itertuples(index=False):
            family_rows.append(
                {
                    "weight": weight,
                    "target_group": family_row.target_group,
                    "mean_delta_auc": family_row.mean_delta_auc,
                    "mean_delta_auc_pr": family_row.mean_delta_auc_pr,
                }
            )
    return pd.DataFrame(summaries), pd.DataFrame(target_rows), pd.DataFrame(family_rows)


def select_weight(candidates):
    eligible = candidates[
        (candidates.mean_delta_auc >= -1e-12)
        & (candidates.mean_delta_auc_pr >= -1e-12)
        & (candidates.nonnegative_auc_families >= 3)
        & (candidates.nonnegative_auc_pr_families >= 3)
    ].copy()
    if eligible.empty:
        return None
    eligible["combined_gain"] = eligible.mean_delta_auc + eligible.mean_delta_auc_pr
    return float(
        eligible.sort_values(
            ["combined_gain", "weight"], ascending=[False, True], kind="stable"
        ).iloc[0].weight
    )


def concentration(frame, delta_column, group_column):
    grouped = (
        frame.groupby(group_column, as_index=False)[delta_column]
        .apply(lambda values: float(np.maximum(values, 0.0).sum()))
        .reset_index()
    )
    value_column = grouped.columns[-1]
    total = float(grouped[value_column].sum())
    return float(grouped[value_column].max() / total) if total > 0 else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dice", type=Path, default=CORE.DICE)
    parser.add_argument("--branch", type=Path, default=CORE.BRANCH)
    parser.add_argument("--run-features", type=Path, default=CORE.RUN_FEATURES)
    parser.add_argument("--development", type=Path, default=CORE.DEVELOPMENT)
    parser.add_argument("--external", type=Path, default=EXTERNAL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=CORE.SEED)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    modules = CORE.load_modules(args.dice, args.branch, args.run_features, args.seed)
    dev_keys = CORE.development_keys(args.development)
    all_keys = set(zip(modules.target_group, modules.target_dataset))
    confirmation_keys = all_keys - dev_keys
    if len(dev_keys) != 33 or len(confirmation_keys) != 35:
        raise ValueError("Expected frozen 33-development/35-confirmation split")
    module_by_key = {
        key: CORE.prepare_target(frame)
        for key, frame in modules.groupby(["target_group", "target_dataset"], sort=True)
    }

    candidates, development_targets, development_families = candidate_table(
        module_by_key, dev_keys
    )
    selected_weight = select_weight(candidates)
    candidates.to_csv(args.output / "development_weight_summary.csv", index=False)
    development_targets.to_csv(
        args.output / "development_weight_targets.csv", index=False
    )
    development_families.to_csv(
        args.output / "development_weight_families.csv", index=False
    )
    if selected_weight is None:
        decision = {
            "development_weight_found": False,
            "confirmation_gate_passed": False,
            "external_gate_run": False,
        }
        with (args.output / "decision.json").open("w", encoding="ascii") as handle:
            json.dump(decision, handle, indent=2, sort_keys=True)
        print(candidates.to_string(index=False))
        print(json.dumps(decision, indent=2, sort_keys=True))
        return

    confirmation_rows = []
    confirmation_predictions = []
    for key in sorted(confirmation_keys):
        frame = module_by_key[key]
        row, score = evaluate_target(frame, selected_weight)
        confirmation_rows.append(row)
        for position, module in enumerate(frame.itertuples(index=False)):
            confirmation_predictions.append(
                {
                    "target_group": key[0],
                    "target_dataset": key[1],
                    "split_seed": args.seed,
                    "target_row_id": int(module.target_row_id),
                    "anchor_score": float(module.anchor_score),
                    "transfer_score": float(module.dice_score),
                    "dart_score": float(score[position]),
                    "anchor_prediction": int(module.anchor_prediction),
                    "dart_prediction": int(score[position] >= 0.5),
                    "label": int(module.label),
                    "labels_joined_after_score_lock": True,
                }
            )
    confirmation = pd.DataFrame(confirmation_rows)
    product = confirmation.copy()
    product["product_line"] = product.target_dataset.str.split("-", n=1).str[0]
    confirmation_concentration = concentration(
        product, "delta_auc_pr", "product_line"
    )
    hard_metric_error = float(
        max(
            confirmation.delta_balanced_accuracy.abs().max(),
            confirmation.delta_mcc.abs().max(),
        )
    )
    confirmation_decision = {
        "criterion_1_hard_invariance": bool(hard_metric_error <= 1e-12),
        "criterion_2_auc": bool(confirmation.delta_auc.mean() >= 0.003),
        "criterion_3_auc_pr": bool(confirmation.delta_auc_pr.mean() >= 0.005),
        "criterion_4_target_breadth": bool(
            (confirmation.delta_auc_pr >= -1e-12).mean() >= 0.60
        ),
        "criterion_5_product_concentration": bool(
            confirmation_concentration <= 0.40
        ),
    }
    confirmation_passed = bool(all(confirmation_decision.values()))

    external_rows = []
    external_predictions = []
    external_decision = {"external_gate_run": confirmation_passed}
    if confirmation_passed:
        external = pd.read_csv(args.external)
        required = {
            "target_group",
            "target_dataset",
            "split_seed",
            "row_id",
            "anchor_score",
            "dice_score",
            "anchor_prediction",
            "label",
            "labels_joined_after_decision",
        }
        if not required.issubset(external.columns):
            raise ValueError("External CARR predictions miss required columns")
        if not external.labels_joined_after_decision.astype(bool).all():
            raise ValueError("External label-join audit failed")
        for key, frame in external.groupby(
            ["target_group", "target_dataset", "split_seed"], sort=True
        ):
            frame = frame.sort_values("row_id").reset_index(drop=True).copy()
            frame["target_row_id"] = frame.row_id.astype(int)
            frame["label"] = frame.label.astype(int)
            row, score = evaluate_target(frame, selected_weight)
            external_rows.append(row)
            for position, module in enumerate(frame.itertuples(index=False)):
                external_predictions.append(
                    {
                        "target_group": key[0],
                        "target_dataset": key[1],
                        "split_seed": int(key[2]),
                        "row_id": int(module.row_id),
                        "anchor_score": float(module.anchor_score),
                        "transfer_score": float(module.dice_score),
                        "dart_score": float(score[position]),
                        "anchor_prediction": int(module.anchor_prediction),
                        "dart_prediction": int(score[position] >= 0.5),
                        "label": int(module.label),
                        "labels_joined_after_score_lock": True,
                    }
                )
        external_run = pd.DataFrame(external_rows)
        external_target = (
            external_run.groupby(["target_group", "target_dataset"], as_index=False)[
                [
                    "delta_balanced_accuracy",
                    "delta_auc",
                    "delta_auc_pr",
                    "delta_mcc",
                ]
            ].mean()
        )
        external_concentration = concentration(
            external_target, "delta_auc_pr", "target_dataset"
        )
        external_hard_error = float(
            max(
                external_run.delta_balanced_accuracy.abs().max(),
                external_run.delta_mcc.abs().max(),
            )
        )
        external_decision.update(
            {
                "external_mean_delta_auc": float(external_target.delta_auc.mean()),
                "external_mean_delta_auc_pr": float(
                    external_target.delta_auc_pr.mean()
                ),
                "external_nonnegative_auc_pr_targets": int(
                    (external_target.delta_auc_pr >= -1e-12).sum()
                ),
                "external_max_positive_gain_fraction": external_concentration,
                "criterion_1_hard_invariance": bool(external_hard_error <= 1e-12),
                "criterion_2_auc": bool(external_target.delta_auc.mean() >= 0.003),
                "criterion_3_auc_pr": bool(
                    external_target.delta_auc_pr.mean() >= 0.010
                ),
                "criterion_4_target_breadth": bool(
                    (external_target.delta_auc_pr >= -1e-12).sum() >= 8
                ),
                "criterion_5_concentration": bool(external_concentration <= 0.35),
                "criterion_6_integrity": True,
            }
        )
        external_decision["external_gate_passed"] = bool(
            all(
                value
                for key, value in external_decision.items()
                if key.startswith("criterion_")
            )
        )
        external_run.to_csv(args.output / "external_15x10_run_metrics.csv", index=False)
        external_target.to_csv(
            args.output / "external_15_target_means.csv", index=False
        )
        pd.DataFrame(external_predictions).to_csv(
            args.output / "external_15x10_module_predictions.csv.gz", index=False
        )

    decision = {
        "development_weight_found": True,
        "selected_weight": selected_weight,
        "confirmation_mean_delta_auc": float(confirmation.delta_auc.mean()),
        "confirmation_mean_delta_auc_pr": float(
            confirmation.delta_auc_pr.mean()
        ),
        "confirmation_hard_metric_max_error": hard_metric_error,
        "confirmation_nonnegative_auc_pr_targets": int(
            (confirmation.delta_auc_pr >= -1e-12).sum()
        ),
        "confirmation_max_product_gain_fraction": confirmation_concentration,
        **confirmation_decision,
        "confirmation_gate_passed": confirmation_passed,
        **external_decision,
        "target_labels_used_by_score_construction": False,
        "hard_prediction_vector_preserved": True,
    }
    confirmation.to_csv(args.output / "confirmation_35_target_metrics.csv", index=False)
    pd.DataFrame(confirmation_predictions).to_csv(
        args.output / "confirmation_35_module_predictions.csv.gz", index=False
    )
    with (args.output / "decision.json").open("w", encoding="ascii") as handle:
        json.dump(decision, handle, indent=2, sort_keys=True)
    manifest = {
        "seed": args.seed,
        "weights": list(WEIGHTS),
        "selected_weight": selected_weight,
        "score_blocks": {"negative": "[0,0.499]", "positive": "[0.501,1]"},
        "dice_sha256": sha256_file(args.dice),
        "external_sha256": sha256_file(args.external),
    }
    with (args.output / "manifest.json").open("w", encoding="ascii") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    print(candidates.to_string(index=False))
    print(confirmation.mean(numeric_only=True).to_string())
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

