from __future__ import annotations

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
INPUT_ROOT = ROOT / "results" / "strict_product_line_excluded"
OUTPUT = (
    ROOT
    / "results"
    / "ccfa_completion"
    / "component_ablation_product_line_excluded_10seed"
)
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
WEIGHT = 0.75


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DICE = load_module("dice_core_for_ablation", ROOT / "src" / "build_dice_evidence.py")
DART = load_module("dart_core_for_ablation", ROOT / "src" / "run_dart.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def product_line(group: str, dataset: str) -> str:
    dataset = str(dataset)
    if group == "PROMISE":
        return "PROMISE/" + ("xerces" if dataset == "xerces-init" else dataset.split("-", 1)[0])
    return f"{group}/{dataset}"


def evaluate(labels: np.ndarray, score: np.ndarray, prediction: np.ndarray | None) -> dict[str, float]:
    row = {
        "auc": float(roc_auc_score(labels, score)),
        "auc_pr": float(average_precision_score(labels, score)),
    }
    if prediction is None:
        row.update({"bacc": np.nan, "mcc": np.nan})
    else:
        row.update(
            {
                "bacc": float(balanced_accuracy_score(labels, prediction)),
                "mcc": float(matthews_corrcoef(labels, prediction)),
            }
        )
    return row


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    input_hashes: dict[str, str] = {}

    for seed in SEEDS:
        path = INPUT_ROOT / f"seed{seed}" / "module_predictions.csv.gz"
        if not path.exists():
            raise FileNotFoundError(path)
        input_hashes[str(seed)] = sha256(path)
        modules = pd.read_csv(path)
        required = {
            "target_group", "target_dataset", "split_seed", "p_ptt", "p_transfer",
            "p_set", "p_relation", "anchor_score", "dice_score", "anchor_prediction",
            "label",
        }
        missing = required.difference(modules.columns)
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")

        for key, frame in modules.groupby(["target_group", "target_dataset", "split_seed"], sort=True):
            labels = frame.label.to_numpy(dtype=int)
            anchor_score = frame.anchor_score.to_numpy(dtype=float)
            anchor_prediction = frame.anchor_prediction.to_numpy(dtype=int)
            ptt_score = frame.p_ptt.to_numpy(dtype=float)
            transfer_score = frame.p_transfer.to_numpy(dtype=float)
            no_ood_anchor_score = 0.4 * ptt_score + 0.6 * transfer_score
            no_ood_anchor_prediction = (no_ood_anchor_score >= 0.5).astype(int)
            set_margin = DICE.robust_margin(frame.p_set.to_numpy(dtype=float))[0]
            relation_margin = DICE.robust_margin(frame.p_relation.to_numpy(dtype=float))[0]
            dice_score = frame.dice_score.to_numpy(dtype=float)

            methods: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
                "OPT-HDP": (anchor_score, anchor_prediction),
                "PTT-only": (ptt_score, (ptt_score >= 0.5).astype(int)),
                "transfer-only": (transfer_score, (transfer_score >= 0.5).astype(int)),
                "OPT-no-OOD": (no_ood_anchor_score, no_ood_anchor_prediction),
                "DICE-only": (dice_score, None),
                "DART-full": (
                    DART.dart_score(anchor_score, dice_score, anchor_prediction, WEIGHT),
                    anchor_prediction,
                ),
                "DART-set-view": (
                    DART.dart_score(anchor_score, set_margin, anchor_prediction, WEIGHT),
                    anchor_prediction,
                ),
                "DART-relation-view": (
                    DART.dart_score(anchor_score, relation_margin, anchor_prediction, WEIGHT),
                    anchor_prediction,
                ),
                "DART-PTT-anchor": (
                    DART.dart_score(ptt_score, dice_score, (ptt_score >= 0.5).astype(int), WEIGHT),
                    (ptt_score >= 0.5).astype(int),
                ),
                "DART-transfer-anchor": (
                    DART.dart_score(transfer_score, dice_score, (transfer_score >= 0.5).astype(int), WEIGHT),
                    (transfer_score >= 0.5).astype(int),
                ),
                "DART-no-OOD-anchor": (
                    DART.dart_score(no_ood_anchor_score, dice_score, no_ood_anchor_prediction, WEIGHT),
                    no_ood_anchor_prediction,
                ),
            }

            for method, (score, prediction) in methods.items():
                metrics = evaluate(labels, np.asarray(score, dtype=float), prediction)
                rows.append(
                    {
                        "target_group": key[0],
                        "target_dataset": key[1],
                        "split_seed": int(key[2]),
                        "product_line": product_line(key[0], key[1]),
                        "method": method,
                        **metrics,
                    }
                )

    runs = pd.DataFrame(rows)
    targets = (
        runs.groupby(["target_group", "target_dataset", "product_line", "method"], as_index=False)
        [["auc", "auc_pr", "bacc", "mcc"]]
        .mean()
    )
    summary = targets.groupby("method", as_index=False)[["auc", "auc_pr", "bacc", "mcc"]].mean()

    comparisons: list[dict[str, object]] = []
    for reference in ("OPT-HDP", "DICE-only"):
        base = targets[targets.method == reference].set_index(["target_group", "target_dataset"])
        for method in sorted(set(targets.method) - {reference}):
            candidate = targets[targets.method == method].set_index(["target_group", "target_dataset"])
            for metric in ("auc", "auc_pr"):
                values = (candidate[metric] - base[metric]).to_numpy(dtype=float)
                comparisons.append(
                    {
                        "method": method,
                        "reference": reference,
                        "metric": metric,
                        "mean_delta": float(np.nanmean(values)),
                        "wins": int(np.sum(values > 1e-12)),
                        "ties": int(np.sum(np.abs(values) <= 1e-12)),
                        "losses": int(np.sum(values < -1e-12)),
                    }
                )

    runs.to_csv(OUTPUT / "run_metrics.csv", index=False)
    targets.to_csv(OUTPUT / "target_means.csv", index=False)
    summary.to_csv(OUTPUT / "method_summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "seeds": list(SEEDS),
                "weight": WEIGHT,
                "target_count": 68,
                "method_count": int(summary.shape[0]),
                "input_hashes": input_hashes,
                "label_use": "labels are used only after reading stored score archives for evaluation",
                "source_protocol": "all source releases from the target product line are excluded",
                "scope": "high-level component diagnostic; no internal primitive ablation is claimed",
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
