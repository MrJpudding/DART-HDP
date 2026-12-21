import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "run_dart.py"
)
SPEC = importlib.util.spec_from_file_location("run_dart", str(MODULE_PATH))
DART = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DART)

STRICT_DART = None
try:
    STRICT_MODULE_PATH = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "run_dart_strict_label_free.py"
    )
    STRICT_SPEC = importlib.util.spec_from_file_location(
        "run_dart_strict_label_free", str(STRICT_MODULE_PATH)
    )
    STRICT_DART = importlib.util.module_from_spec(STRICT_SPEC)
    STRICT_SPEC.loader.exec_module(STRICT_DART)
except Exception:
    STRICT_DART = None

DIRECT_MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "evaluate_direct_baselines.py"
)
DIRECT_SPEC = importlib.util.spec_from_file_location(
    "evaluate_direct_baselines", str(DIRECT_MODULE_PATH)
)
DIRECT = importlib.util.module_from_spec(DIRECT_SPEC)
DIRECT_SPEC.loader.exec_module(DIRECT)

EFFORT_MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "analyze_effort_aware.py"
)
EFFORT_SPEC = importlib.util.spec_from_file_location(
    "analyze_effort_aware", str(EFFORT_MODULE_PATH)
)
EFFORT = importlib.util.module_from_spec(EFFORT_SPEC)
EFFORT_SPEC.loader.exec_module(EFFORT)


class DartInvariantTest(unittest.TestCase):
    def test_partition_is_exactly_preserved(self):
        anchor = np.array([0.1, 0.4, 0.6, 0.9])
        transfer = np.array([0.9, 0.1, 0.8, 0.2])
        prediction = np.array([0, 0, 1, 1])
        for weight in DART.WEIGHTS:
            score = DART.dart_score(anchor, transfer, prediction, weight)
            self.assertTrue(
                np.array_equal(score >= 0.5, prediction.astype(bool))
            )
            self.assertLess(score[prediction == 0].max(), 0.5)
            self.assertGreater(score[prediction == 1].min(), 0.5)

    def test_empty_anchor_block_is_supported(self):
        anchor = np.array([0.6, 0.7, 0.8])
        transfer = np.array([0.2, 0.9, 0.1])
        prediction = np.ones(3, dtype=int)
        score = DART.dart_score(anchor, transfer, prediction, 0.75)
        self.assertTrue(np.all(score > 0.5))
        self.assertTrue(np.array_equal(score >= 0.5, prediction.astype(bool)))

    @unittest.skipIf(STRICT_DART is None, "Optional upstream strict harness not installed")
    def test_vectorized_tokens_match_registered_implementation(self):
        import pandas as pd

        frame = pd.DataFrame(
            {
                "a": [0.0, 1.0, 3.0],
                "b": [2.0, 2.0, 5.0],
            }
        )
        references, context = STRICT_DART.DICE.fit_token_reference(frame)
        registered = np.stack(
            STRICT_DART.DICE.transform_tokens(frame, references, context), axis=0
        )
        vectorized = STRICT_DART.transform_token_array(
            frame, references, context
        )
        self.assertTrue(np.array_equal(registered, vectorized))

    def test_auc_decomposition_matches_direct_pair_count(self):
        labels = np.array([1, 0, 1, 0, 1, 0], dtype=int)
        anchor_prediction = np.array([1, 1, 1, 0, 0, 0], dtype=int)
        score = np.array([0.9, 0.7, 0.8, 0.2, 0.4, 0.1], dtype=float)

        positives = np.flatnonzero(labels == 1)
        negatives = np.flatnonzero(labels == 0)
        direct = 0.0
        for positive in positives:
            for negative in negatives:
                direct += float(score[positive] > score[negative])
                direct += 0.5 * float(score[positive] == score[negative])

        tp = np.flatnonzero((labels == 1) & (anchor_prediction == 1))
        tn = np.flatnonzero((labels == 0) & (anchor_prediction == 0))
        fp = np.flatnonzero((labels == 0) & (anchor_prediction == 1))
        fn = np.flatnonzero((labels == 1) & (anchor_prediction == 0))

        def concordance(left, right):
            value = 0.0
            for positive in left:
                for negative in right:
                    value += float(score[positive] > score[negative])
                    value += 0.5 * float(score[positive] == score[negative])
            return value

        decomposed = (
            len(tp) * len(tn)
            + concordance(tp, fp)
            + concordance(fn, tn)
        )
        self.assertEqual(direct, decomposed)

    def test_direct_block_baselines_preserve_predictions(self):
        anchor = np.array([0.1, 0.4, 0.6, 0.9])
        transfer = np.array([0.9, 0.1, 0.8, 0.2])
        prediction = np.array([0, 0, 1, 1])
        for weight in (0.0, 0.5, 0.75, 1.0):
            score = DIRECT.block_rank_score(
                anchor, transfer, prediction, weight
            )
            self.assertTrue(np.array_equal(score >= 0.5, prediction.astype(bool)))

    def test_effort_metrics_reward_early_defect(self):
        labels = np.array([1, 0, 0, 0], dtype=int)
        effort = np.ones(4, dtype=float)
        good = EFFORT.effort_metrics(
            labels, effort, np.array([1.0, 0.3, 0.2, 0.1]), "score"
        )
        bad = EFFORT.effort_metrics(
            labels, effort, np.array([0.1, 0.3, 0.2, 1.0]), "score"
        )
        self.assertGreater(good["popt"], bad["popt"])
        self.assertGreater(good["recall_at_20_effort"], bad["recall_at_20_effort"])

    @unittest.skipIf(STRICT_DART is None, "Optional upstream strict harness not installed")
    def test_strict_device_resolver_accepts_cpu(self):
        self.assertEqual(str(STRICT_DART.resolve_device("cpu")), "cpu")

    @unittest.skipIf(STRICT_DART is None, "Optional upstream strict harness not installed")
    def test_label_safe_source_setup_excludes_target_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / "source.csv"
            target_path = root / "target.csv"
            pd.DataFrame({"x": [1.0, 2.0], "label": [0, 1]}).to_csv(
                source_path, index=False
            )
            pd.DataFrame({"x": [3.0, 4.0], "label": [1, 0]}).to_csv(
                target_path, index=False
            )
            datasets = [
                SimpleNamespace(
                    group="G", name="source", path=source_path,
                    x=pd.DataFrame({"x": [1.0, 2.0]}), y=None,
                ),
                SimpleNamespace(
                    group="G", name="target", path=target_path,
                    x=pd.DataFrame({"x": [3.0, 4.0]}), y=None,
                ),
            ]
            selection = pd.DataFrame(
                {
                    "source_group": ["G"],
                    "source_dataset": ["source"],
                    "conservative_rank": [1],
                    "ensemble_weight": [1.0],
                }
            )
            sources, weights, labels = STRICT_DART.source_setup_label_safe(
                datasets, selection, ("G", "target")
            )
            self.assertEqual(len(sources), 1)
            self.assertTrue(np.array_equal(labels[0], np.array([0, 1])))
            self.assertTrue(np.array_equal(sources[0].y.to_numpy(), labels[0]))
            self.assertEqual(float(weights[0]), 1.0)
            self.assertIsNone(datasets[1].y)

    @unittest.skipIf(STRICT_DART is None, "Optional upstream strict harness not installed")
    def test_active_target_label_guard_blocks_early_access(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "target.csv"
            pd.DataFrame({"x": [1.0], "label": [1]}).to_csv(path, index=False)
            STRICT_DART.ACTIVE_TARGET_PATH = path.resolve()
            STRICT_DART.ACTIVE_TARGET_UNLOCKED = False
            with self.assertRaises(RuntimeError):
                STRICT_DART.read_labels(path)
            STRICT_DART.ACTIVE_TARGET_UNLOCKED = True
            self.assertTrue(np.array_equal(STRICT_DART.read_labels(path), [1]))
            STRICT_DART.ACTIVE_TARGET_PATH = None


if __name__ == "__main__":
    unittest.main()
