"""Core DART-Operator implementation for Decision-Anchored Rank Transfer (DART-HDP).

Implements the blockwise rank-barycenter and disjoint-interval projection
operator described in:

    Sipeng Zhang and Min Wang, "DART-HDP: Decision-Anchored Rank Transfer for
    Heterogeneous Defect Prediction", IEEE Transactions on Software Engineering.

This module is completely self-contained and requires only NumPy, SciPy, and
scikit-learn.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)


DEFAULT_WEIGHT: float = 0.75
DEFAULT_THRESHOLD: float = 0.5
DEFAULT_EPSILON: float = 0.001
CANDIDATE_WEIGHTS: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)


def rank01(values: np.ndarray) -> np.ndarray:
    """Compute midrank percentile scores in [0, 1] for a 1-D finite array."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=float)
    if n == 1:
        return np.array([0.5], dtype=float)
    return (rankdata(arr, method="average") - 1.0) / (n - 1.0)


def dart_score(
    anchor_score: np.ndarray,
    transfer_score: np.ndarray,
    anchor_prediction: np.ndarray,
    weight: float = DEFAULT_WEIGHT,
    threshold: float = DEFAULT_THRESHOLD,
    epsilon: float = DEFAULT_EPSILON,
) -> np.ndarray:
    """Apply the DART-Operator within each anchor decision block.

    Parameters
    ----------
    anchor_score : array-like of shape (n_modules,)
        Continuous risk score from the anchor predictor (e.g., DART-Anchor).
    transfer_score : array-like of shape (n_modules,)
        Continuous auxiliary ordering score from the heterogeneous ranker
        (e.g., DART-Ranker).
    anchor_prediction : array-like of shape (n_modules,)
        Binary anchor hard decisions in {0, 1}.
    weight : float, default=0.75
        Global rank-fusion weight w in [0, 1].
    threshold : float, default=0.5
        Operating decision threshold tau.
    epsilon : float, default=0.001
        Half-margin separating the projected negative and positive intervals.

    Returns
    -------
    score : np.ndarray of shape (n_modules,)
        Projected DART-HDP score satisfying ``(score >= threshold) == anchor_prediction``
        for every module.
    """
    q = np.asarray(anchor_score, dtype=float)
    t = np.asarray(transfer_score, dtype=float)
    a = np.asarray(anchor_prediction, dtype=int)

    if q.ndim != 1 or t.ndim != 1 or a.ndim != 1:
        raise ValueError("DART score inputs must be 1-D arrays")
    if len(q) != len(t) or len(q) != len(a):
        raise ValueError("DART score input length mismatch (F-H2)")
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(t)):
        raise ValueError("DART score input must be finite (F-H1)")
    if not np.all((a == 0) | (a == 1)):
        raise ValueError("anchor_prediction must be binary in {0, 1}")
    w = float(weight)
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"weight must be in [0, 1], got {w}")
    tau = float(threshold)
    eps = float(epsilon)
    if not (0.0 < eps < min(tau, 1.0 - tau)):
        raise ValueError(f"epsilon={eps} invalid for threshold={tau}")

    score = np.empty(len(a), dtype=float)
    neg_span = tau - eps
    pos_low = tau + eps
    pos_span = 1.0 - pos_low

    for block in (0, 1):
        mask = a == block
        if not np.any(mask):
            continue
        r_q = rank01(q[mask])
        r_t = rank01(t[mask])
        r_w = (1.0 - w) * r_q + w * r_t
        refined = rank01(r_w)
        if block == 0:
            score[mask] = neg_span * refined
        else:
            score[mask] = pos_low + pos_span * refined

    if not np.array_equal((score >= tau).astype(int), a):
        raise ValueError("DART score changed the anchor decision partition")
    return score


def auc_decomposition(
    labels: np.ndarray,
    anchor_prediction: np.ndarray,
    score: np.ndarray,
) -> dict[str, float]:
    """Compute exact blockwise AUC decomposition and attainable bounds.

    Returns the fixed cross-block term (TP*TN), the two mutable within-block
    concordance terms C(TP, FP) and C(FN, TN), the reconstructed AUC, and the
    exact lower/upper attainable AUC bounds under the fixed anchor partition.
    """
    y = np.asarray(labels, dtype=int)
    a = np.asarray(anchor_prediction, dtype=int)
    s = np.asarray(score, dtype=float)

    tp = np.flatnonzero((y == 1) & (a == 1))
    tn = np.flatnonzero((y == 0) & (a == 0))
    fp = np.flatnonzero((y == 0) & (a == 1))
    fn = np.flatnonzero((y == 1) & (a == 0))

    n_pos = len(tp) + len(fn)
    n_neg = len(tn) + len(fp)
    denom = float(n_pos * n_neg)
    if denom == 0.0:
        raise ValueError("AUC decomposition requires at least one positive and one negative module")

    def concordance(pos_idx: np.ndarray, neg_idx: np.ndarray) -> float:
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            return 0.0
        diff = s[pos_idx][:, None] - s[neg_idx][None, :]
        return float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))

    cross_fixed = float(len(tp) * len(tn))
    c_tp_fp = concordance(tp, fp)
    c_fn_tn = concordance(fn, tn)
    max_within = float(len(tp) * len(fp) + len(fn) * len(tn))
    irreparable_fn_fp = float(len(fn) * len(fp))

    return {
        "auc_reconstructed": (cross_fixed + c_tp_fp + c_fn_tn) / denom,
        "auc_lower_bound": cross_fixed / denom,
        "auc_upper_bound": (cross_fixed + max_within) / denom,
        "safe_opportunity": max_within / denom,
        "irreparable_error": irreparable_fn_fp / denom,
    }


def compute_metrics(
    labels: np.ndarray,
    score: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float]:
    """Compute the four primary metrics reported in the paper."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(score, dtype=float)
    p = np.asarray(prediction, dtype=int)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "auc": float(roc_auc_score(y, s)),
        "auc_pr": float(average_precision_score(y, s)),
        "mcc": float(matthews_corrcoef(y, p)),
    }
