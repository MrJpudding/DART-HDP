"""Behavior check for the recovered, deleted DTRMM-author scripts.

This is a clean adapter, not a copy of the unlicensed upstream files and not a
claim of a complete official implementation. It reproduces the observable LR
workflow on the scripts' hard-coded ar6 -> PC4 example so that the recovered
artifact can be classified as runnable or incomplete.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


SOURCE_COLUMNS = list(range(0, 11)) + list(range(12, 29))
TARGET_COLUMNS = [
    27, 30, 5, 9, 4, 31, 32, 35, 23, 34, 17, 24, 25, 15,
    19, 33, 21, 36, 2, 28, 12, 0, 8, 20, 3, 7, 26, 29,
]


def labels(frame: pd.DataFrame) -> np.ndarray:
    for name in ("bug", "class", "Defective", "defects"):
        if name in frame.columns:
            return frame[name].to_numpy(dtype=int)
    raise ValueError("No recognized defect-label column")


def smote(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(y.astype(int))
    minority = int(counts[counts > 0].min())
    if minority < 2:
        raise ValueError("SMOTE requires at least two minority samples")
    return SMOTE(random_state=seed, k_neighbors=min(5, minority - 1)).fit_resample(x, y)


def metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float | int]:
    pred = (score >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    pd_value = recall_score(y_true, pred, zero_division=0)
    pf = fp / (fp + tn) if fp + tn else 0.0
    specificity = 1.0 - pf
    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "auc_score": roc_auc_score(y_true, score),
        "auc_hard": roc_auc_score(y_true, pred),
        "auc_pr": average_precision_score(y_true, score),
        "f1": f1_score(y_true, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "pd": pd_value,
        "pf": pf,
        "gmean": float(np.sqrt(pd_value * specificity)),
        "d2h": float(np.sqrt((1.0 - pd_value) ** 2 + pf**2) / np.sqrt(2.0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = pd.read_csv(args.source)
    target = pd.read_csv(args.target)
    source_x = source.iloc[:, SOURCE_COLUMNS].to_numpy(dtype=float)
    target_x = target.iloc[:, TARGET_COLUMNS].to_numpy(dtype=float)
    source_x, source_y = smote(source_x, labels(source), args.seed)
    target_x, target_y = smote(target_x, labels(target), args.seed)

    target_train_x, target_test_x, target_train_y, target_test_y = train_test_split(
        target_x, target_y, test_size=0.30, random_state=args.seed
    )
    merged_x = np.concatenate([source_x, target_train_x], axis=0)
    merged_y = np.concatenate([source_y, target_train_y], axis=0)
    train_x, _, train_y, _ = train_test_split(
        merged_x, merged_y, test_size=0.20, random_state=args.seed + 1
    )
    noise = np.random.RandomState(args.seed).normal(0.0, 0.1, train_x.shape)
    max_iter = 10000
    model = LogisticRegression(random_state=0, solver="lbfgs", max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train_x + noise, train_y)
    score = model.predict_proba(target_test_x)[:, 1]

    result = {
        "status": "sanity_only",
        "source": str(args.source.resolve()),
        "target": str(args.target.resolve()),
        "seed": args.seed,
        "source_rows_after_smote": int(len(source_y)),
        "target_rows_after_smote": int(len(target_y)),
        "test_rows": int(len(target_test_y)),
        "solver_iterations": int(model.n_iter_[0]),
        "solver_converged": not any(
            issubclass(item.category, ConvergenceWarning) for item in caught
        ),
        "protocol_warning": (
            "Target labels and target-wide pre-split SMOTE are used, matching "
            "the observable recovered workflow; this is not strict label-free HDP."
        ),
        **metrics(target_test_y, score),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
