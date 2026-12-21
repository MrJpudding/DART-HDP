"""Self-contained unit tests for the DART-Operator and theoretical guarantees."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dart_operator import (  # noqa: E402
    CANDIDATE_WEIGHTS,
    auc_decomposition,
    compute_metrics,
    dart_score,
    rank01,
)


class DartOperatorContractTest(unittest.TestCase):
    def test_exact_decision_preservation_across_weights(self):
        rng = np.random.default_rng(20260813)
        for _ in range(50):
            n = int(rng.integers(5, 120))
            anchor = rng.uniform(0.0, 1.0, size=n)
            transfer = rng.normal(0.0, 5.0, size=n)
            prediction = (anchor >= 0.5).astype(int)
            for weight in (0.0, *CANDIDATE_WEIGHTS):
                score = dart_score(anchor, transfer, prediction, weight=weight)
                self.assertTrue(
                    np.array_equal((score >= 0.5).astype(int), prediction)
                )
                if np.any(prediction == 0):
                    self.assertLess(score[prediction == 0].max(), 0.5)
                if np.any(prediction == 1):
                    self.assertGreater(score[prediction == 1].min(), 0.5)

    def test_single_block_and_singleton_edge_cases(self):
        for pred_val in (0, 1):
            anchor = np.array([0.6, 0.7, 0.8])
            transfer = np.array([0.2, 0.9, 0.1])
            prediction = np.full(3, pred_val, dtype=int)
            score = dart_score(anchor, transfer, prediction, weight=0.75)
            self.assertTrue(np.array_equal((score >= 0.5).astype(int), prediction))

        singleton = dart_score(np.array([0.2]), np.array([0.9]), np.array([0]), weight=0.75)
        self.assertLess(singleton[0], 0.5)

    def test_monotone_scale_invariance(self):
        anchor = np.array([0.1, 0.25, 0.4, 0.6, 0.75, 0.9])
        transfer = np.array([0.8, 0.2, 0.5, 0.3, 0.9, 0.1])
        prediction = (anchor >= 0.5).astype(int)

        s1 = dart_score(anchor, transfer, prediction, weight=0.75)
        s2 = dart_score(np.exp(anchor * 3.0), transfer ** 3 + 10.0, prediction, weight=0.75)
        np.testing.assert_allclose(s1, s2, atol=1e-12)

    def test_rank01_average_ties(self):
        ranks = rank01(np.array([1.0, 1.0, 3.0]))
        np.testing.assert_allclose(ranks, np.array([0.25, 0.25, 1.0]))

    def test_auc_decomposition_matches_sklearn_and_bounds(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            labels = rng.integers(0, 2, size=40)
            if labels.sum() == 0 or labels.sum() == len(labels):
                continue
            anchor = rng.uniform(0.0, 1.0, size=40)
            transfer = rng.uniform(0.0, 1.0, size=40)
            prediction = (anchor >= 0.5).astype(int)
            score = dart_score(anchor, transfer, prediction, weight=0.75)

            decomp = auc_decomposition(labels, prediction, score)
            sklearn_auc = float(roc_auc_score(labels, score))
            self.assertAlmostEqual(decomp["auc_reconstructed"], sklearn_auc, places=12)
            self.assertGreaterEqual(sklearn_auc + 1e-12, decomp["auc_lower_bound"])
            self.assertLessEqual(sklearn_auc - 1e-12, decomp["auc_upper_bound"])
            self.assertAlmostEqual(
                decomp["auc_lower_bound"] + decomp["safe_opportunity"] + decomp["irreparable_error"],
                1.0,
                places=12,
            )

    def test_confusion_matrix_metrics_unchanged(self):
        labels = np.array([1, 0, 1, 0, 1, 0, 1, 0])
        anchor = np.array([0.9, 0.7, 0.6, 0.8, 0.2, 0.1, 0.4, 0.3])
        transfer = np.array([0.1, 0.9, 0.8, 0.2, 0.9, 0.1, 0.7, 0.4])
        prediction = (anchor >= 0.5).astype(int)
        score = dart_score(anchor, transfer, prediction, weight=0.75)

        m_anchor = compute_metrics(labels, anchor, prediction)
        m_dart = compute_metrics(labels, score, (score >= 0.5).astype(int))
        self.assertEqual(m_anchor["balanced_accuracy"], m_dart["balanced_accuracy"])
        self.assertEqual(m_anchor["mcc"], m_dart["mcc"])

    def test_fail_fast_input_validation(self):
        with self.assertRaises(ValueError):
            dart_score(np.array([0.1, 0.6]), np.array([0.2]), np.array([0, 1]), 0.75)
        with self.assertRaises(ValueError):
            dart_score(np.array([np.nan, 0.6]), np.array([0.2, 0.3]), np.array([0, 1]), 0.75)
        with self.assertRaises(ValueError):
            dart_score(np.array([0.1, np.inf]), np.array([0.2, 0.3]), np.array([0, 1]), 0.75)
        with self.assertRaises(ValueError):
            dart_score(np.array([0.1, 0.6]), np.array([0.2, 0.3]), np.array([0, 2]), 0.75)
        with self.assertRaises(ValueError):
            dart_score(np.array([0.1, 0.6]), np.array([0.2, 0.3]), np.array([0, 1]), 1.5)


if __name__ == "__main__":
    unittest.main()
