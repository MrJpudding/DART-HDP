import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PATH = Path(__file__).resolve().parent.parent / "src" / "run_dart_cpdp.py"
MODULE = None
try:
    SPEC = importlib.util.spec_from_file_location("run_dart_cpdp", PATH)
    MODULE = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(MODULE)
except Exception:
    MODULE = None


@unittest.skipIf(MODULE is None, "Optional upstream CPDP harness not installed")
class DartCpdpInvariantTest(unittest.TestCase):
    def test_preserves_anchor_partition(self):
        anchor = np.array([0.1, 0.4, 0.6, 0.9])
        transfer = np.array([0.9, 0.2, 0.8, 0.1])
        prediction = (anchor >= 0.5).astype(int)
        score = MODULE.dart_score(anchor, transfer, prediction)
        self.assertTrue(np.array_equal((score >= 0.5).astype(int), prediction))

    def test_rank01_uses_average_tie_ranks(self):
        ranks = MODULE.rank01(np.array([1.0, 1.0, 3.0]))
        np.testing.assert_allclose(ranks, np.array([0.25, 0.25, 1.0]))

    def test_label_free_split_does_not_depend_on_labels(self):
        first = MODULE.CPDP.Dataset("G", "D", pd.DataFrame({"x": range(20)}), pd.Series([0] * 10 + [1] * 10))
        second = MODULE.CPDP.Dataset("G", "D", first.x.copy(), 1 - first.y)
        first_split = MODULE.label_free_split(first, 42)
        second_split = MODULE.label_free_split(second, 42)
        self.assertTrue(first_split[0].equals(second_split[0]))
        self.assertTrue(first_split[1].equals(second_split[1]))
        np.testing.assert_array_equal(first_split[3], second_split[3])


if __name__ == "__main__":
    unittest.main()
