from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = Path(
    r"C:\Users\11745\Documents\Codex\2026-07-28"
    r"\outputs-project7-resume-prompt-md\work\tac_tbts_experiment"
)
STRICT_PATH = EXPERIMENT / "run_strict_inductive_protocol_robustness.py"
DART_PATH = ROOT / "src" / "run_dart.py"
PROCESSED = EXPERIMENT / "data_ccfa_scope"
OUTPUT = ROOT / "results" / "strict_tgtbts"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
WEIGHT = 0.75
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260805


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STRICT = load_module("strict_protocol", STRICT_PATH)
DART = load_module("dart_core", DART_PATH)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_free_split(size, seed):
    identifiers = np.arange(size, dtype=int)
    train_ids, test_ids = train_test_split(
        identifiers,
        test_size=0.3,
        random_state=int(seed),
        shuffle=True,
    )
    return np.asarray(train_ids, dtype=int), np.asarray(test_ids, dtype=int)


def bootstrap_ci(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    samples = rng.choice(
        values,
        size=(BOOTSTRAP_REPLICATES, len(values)),
        replace=True,
    ).mean(axis=1)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return float(lower), float(upper)


def paired_rank_biserial(delta):
    delta = np.asarray(delta, dtype=float)
    nonzero = delta[np.abs(delta) > 1e-15]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def run_seed(datasets, seed):
    rows = []
    modules = []
    selections = []
    for target_index, target in enumerate(datasets, start=1):
        train_ids, test_ids = label_free_split(len(target.x), seed)
        train_x = target.x.iloc[train_ids]
        test_x = target.x.iloc[test_ids]
        selection_target = SimpleNamespace(
            group=target.group,
            name=target.name,
            x=train_x,
        )
        selection = STRICT.train_only_selection(
            datasets, selection_target, train_x, 3
        )
        selection["split_seed"] = int(seed)
        selections.append(selection)
        diagnostics = STRICT.target_selection_diagnostics(
            selection, selection_target
        )
        alpha = STRICT.tg_alpha(diagnostics)
        sources, weights, source_labels, source_text = STRICT.source_setup(
            datasets, selection_target, selection, 3
        )
        train_values = train_x.to_numpy(dtype=float)
        test_values = test_x[train_x.columns].to_numpy(dtype=float)
        source_arrays = [
            STRICT.align_source_to_target(source.x, train_x).to_numpy(dtype=float)
            for source in sources
        ]
        transfer_score = STRICT.compute_tbts(
            sources,
            source_arrays,
            source_labels,
            weights,
            train_x,
            test_x,
            train_values,
            test_values,
            STRICT.tendency_factors(
                source_arrays, source_labels, train_values
            ),
        )
        tails = STRICT.target_tendency_family(train_x, test_x)
        ptt_score = np.clip(
            0.5 * tails["positive_tail_q60_wlr"]
            + 0.5 * tails["positive_tail_q65_wlr"],
            STRICT.EPS,
            1.0 - STRICT.EPS,
        )
        lambda_transfer = 1.0 - alpha if diagnostics["ood_penalty"] <= 0.05 else 0.0
        anchor_score = (
            (1.0 - lambda_transfer) * ptt_score
            + lambda_transfer * transfer_score
        )
        anchor_prediction = (anchor_score >= 0.5).astype(int)
        dart_score = DART.dart_score(
            anchor_score, transfer_score, anchor_prediction, WEIGHT
        )

        # Target labels are first read after all scores are fixed.
        labels = target.y.iloc[test_ids].to_numpy(dtype=int)
        anchor_metrics = DART.metrics(labels, anchor_score, anchor_prediction)
        dart_metrics = DART.metrics(labels, dart_score, anchor_prediction)
        row = {
            "target_group": target.group,
            "target_dataset": target.name,
            "split_seed": int(seed),
            "weight": WEIGHT,
            "selected_sources": source_text,
            "target_partition_uses_labels": False,
            "source_selection_uses_target_labels": False,
        }
        for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc"):
            row["anchor_" + metric] = anchor_metrics[metric]
            row["dart_" + metric] = dart_metrics[metric]
            row["delta_" + metric] = dart_metrics[metric] - anchor_metrics[metric]
        rows.append(row)
        for position, row_id in enumerate(test_ids):
            modules.append(
                {
                    "target_group": target.group,
                    "target_dataset": target.name,
                    "split_seed": int(seed),
                    "target_row_id": int(row_id),
                    "row_position": int(position),
                    "anchor_score": float(anchor_score[position]),
                    "transfer_score": float(transfer_score[position]),
                    "dart_score": float(dart_score[position]),
                    "anchor_prediction": int(anchor_prediction[position]),
                    "dart_prediction": int(dart_score[position] >= 0.5),
                    "label": int(labels[position]),
                    "labels_joined_after_all_scores": True,
                }
            )
        print(
            "seed={} [{}/{}] {}/{}".format(
                seed, target_index, len(datasets), target.group, target.name
            ),
            flush=True,
        )
    return pd.DataFrame(rows), pd.DataFrame(modules), pd.concat(selections, ignore_index=True)


def summarize(runs):
    targets = runs.groupby(
        ["target_group", "target_dataset"], as_index=False
    )[
        [
            "anchor_balanced_accuracy",
            "dart_balanced_accuracy",
            "delta_balanced_accuracy",
            "anchor_auc",
            "dart_auc",
            "delta_auc",
            "anchor_auc_pr",
            "dart_auc_pr",
            "delta_auc_pr",
            "anchor_mcc",
            "dart_mcc",
            "delta_mcc",
        ]
    ].mean()
    statistics = []
    p_values = {}
    for metric in ("auc", "auc_pr"):
        delta = targets["delta_" + metric].to_numpy(float)
        test = wilcoxon(delta, alternative="greater", zero_method="wilcox")
        lower, upper = bootstrap_ci(delta)
        p_values[metric] = float(test.pvalue)
        statistics.append(
            {
                "metric": metric,
                "mean_delta": float(delta.mean()),
                "median_delta": float(np.median(delta)),
                "wins": int((delta > 1e-12).sum()),
                "ties": int((np.abs(delta) <= 1e-12).sum()),
                "losses": int((delta < -1e-12).sum()),
                "bootstrap_ci_lower": lower,
                "bootstrap_ci_upper": upper,
                "wilcoxon_statistic": float(test.statistic),
                "wilcoxon_p_raw": float(test.pvalue),
                "paired_rank_biserial": paired_rank_biserial(delta),
            }
        )
    ordered = sorted(p_values, key=p_values.get)
    adjusted = {}
    running = 0.0
    for index, metric in enumerate(ordered):
        value = min(1.0, (len(ordered) - index) * p_values[metric])
        running = max(running, value)
        adjusted[metric] = running
    statistics = pd.DataFrame(statistics)
    statistics["wilcoxon_p_holm"] = statistics.metric.map(adjusted)
    return targets, statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = STRICT.load_datasets(PROCESSED)
    if len(datasets) != 68:
        raise ValueError("Expected 68 strict datasets")

    run_frames = []
    module_frames = []
    selection_frames = []
    for seed in args.seeds:
        runs, modules, selections = run_seed(datasets, int(seed))
        run_frames.append(runs)
        module_frames.append(modules)
        selection_frames.append(selections)
    runs = pd.concat(run_frames, ignore_index=True)
    modules = pd.concat(module_frames, ignore_index=True)
    selections = pd.concat(selection_frames, ignore_index=True)
    expected_runs = 68 * len(args.seeds)
    if len(runs) != expected_runs:
        raise ValueError("Strict TG-TBTS run coverage mismatch")
    if not np.array_equal(
        modules.anchor_prediction.to_numpy(int),
        modules.dart_prediction.to_numpy(int),
    ):
        raise ValueError("DART changed strict TG-TBTS predictions")

    targets, statistics = summarize(runs)
    hard_error = float(
        max(runs.delta_balanced_accuracy.abs().max(), runs.delta_mcc.abs().max())
    )
    auc = statistics.loc[statistics.metric == "auc"].iloc[0]
    auc_pr = statistics.loc[statistics.metric == "auc_pr"].iloc[0]
    decision = {
        "seeds": [int(seed) for seed in args.seeds],
        "target_count": int(len(targets)),
        "run_count": int(len(runs)),
        "mean_delta_auc": float(targets.delta_auc.mean()),
        "mean_delta_auc_pr": float(targets.delta_auc_pr.mean()),
        "nonnegative_auc_targets": int((targets.delta_auc >= -1e-12).sum()),
        "nonnegative_auc_pr_targets": int((targets.delta_auc_pr >= -1e-12).sum()),
        "hard_metric_max_error": hard_error,
        "prediction_vectors_equal": True,
        "target_partition_uses_labels": False,
        "source_selection_uses_target_labels": False,
        "selected_weight": WEIGHT,
    }
    if len(args.seeds) == 1:
        decision.update(
            {
                "criterion_1_auc_positive": bool(targets.delta_auc.mean() > 0.0),
                "criterion_2_auc_pr_positive": bool(targets.delta_auc_pr.mean() > 0.0),
                "criterion_3_prediction_invariance": bool(hard_error <= 1e-12),
                "criterion_4_complete_coverage": bool(len(targets) == 68),
            }
        )
        decision["strict_pilot_gate_passed"] = bool(
            all(
                value
                for key, value in decision.items()
                if key.startswith("criterion_")
            )
        )
    else:
        decision.update(
            {
                "criterion_1_auc_positive": bool(targets.delta_auc.mean() > 0.0),
                "criterion_2_auc_pr_positive": bool(targets.delta_auc_pr.mean() > 0.0),
                "criterion_3_auc_breadth": bool((targets.delta_auc >= -1e-12).mean() >= 0.55),
                "criterion_4_auc_pr_breadth": bool((targets.delta_auc_pr >= -1e-12).mean() >= 0.55),
                "criterion_5_prediction_invariance": bool(hard_error <= 1e-12),
                "criterion_6_complete_coverage": bool(len(runs) == 680 and len(targets) == 68),
                "strict_statistics_supportive": bool(
                    auc.wilcoxon_p_holm < 0.05
                    and auc_pr.wilcoxon_p_holm < 0.05
                    and auc.bootstrap_ci_lower > 0.0
                    and auc_pr.bootstrap_ci_lower > 0.0
                ),
            }
        )
        decision["strict_full_gate_passed"] = bool(
            all(
                value
                for key, value in decision.items()
                if key.startswith("criterion_")
            )
        )

    runs.to_csv(args.output / "run_metrics.csv", index=False)
    targets.to_csv(args.output / "target_means.csv", index=False)
    statistics.to_csv(args.output / "statistical_tests.csv", index=False)
    modules.to_csv(args.output / "module_predictions.csv.gz", index=False)
    selections.to_csv(args.output / "selected_sources.csv", index=False)
    (args.output / "decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "script_sha256": sha256_file(Path(__file__)),
                "seeds": [int(seed) for seed in args.seeds],
                "weight": WEIGHT,
                "target_partition_uses_labels": False,
                "source_selection_uses_target_labels": False,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )
    print(statistics.to_string(index=False))
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
