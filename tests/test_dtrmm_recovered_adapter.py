import unittest

import numpy as np

from baseline_sources.adapters.run_dtrmm_recovered_sanity import (
    SOURCE_COLUMNS,
    TARGET_COLUMNS,
    metrics,
)


class RecoveredDtrmmAdapterTest(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(len(SOURCE_COLUMNS), 28)
        self.assertEqual(len(TARGET_COLUMNS), 28)
        result = metrics(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.7, 0.4, 0.9]),
        )
        self.assertEqual(
            (result["tn"], result["fp"], result["fn"], result["tp"]),
            (1, 1, 1, 1),
        )
        self.assertEqual(result["balanced_accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
