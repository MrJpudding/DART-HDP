from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


ROOT = Path(__file__).resolve().parent.parent
PACE_ROOT = Path(r"C:\Users\11745\Desktop\PACE-HDP-Research-20260805")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CORE = load_module("pace_core", PACE_ROOT / "src" / "run_pace_stage1.py")
DART = load_module("dart_core", ROOT / "src" / "run_dart.py")

EVIDENCE = ROOT / "results" / "evidence"
OUTPUT = ROOT / "results" / "dart_full68_10seed"
OFFICIAL = (
    CORE.EXPERIMENT
    / "final_statistical_suite_ccfa_scope_with_ksete_py_10seed"
    / "final_combined_run_metrics_ccfa_scope_with_ksete_py.csv"
)
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
WEIGHT = 0.75
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260805


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_ci(values, replicates=BOOTSTRAP_REPLICATES):
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    samples = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return float(lower), float(upper)


def cliffs_delta(first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    greater = 0
    smaller = 0
    for value in first:
        greater += int(np.sum(value > second))
        smaller += int(np.sum(value < second))
    return float((greater - smaller) / (len(first) * len(second)))


def paired_rank_biserial(delta):
    delta = np.asarray(delta, dtype=float)
    nonzero = delta[np.abs(delta) > 1e-15]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    return float((positive - negative) / (positive + negative))


def holm_adjust(p_values):
    names = list(p_values)
    ordered = sorted(names, key=lambda name: p_values[name])
    adjusted = {}
    running = 0.0
    total = len(ordered)
    for index, name in enumerate(ordered):
        value = min(1.0, (total - index) * float(p_values[name]))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--branch", type=Path, default=CORE.BRANCH)
    parser.add_argument("--run-features", type=Path, default=CORE.RUN_FEATURES)
    parser.add_argument("--official", type=Path, default=OFFICIAL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    official = pd.read_csv(args.official)
    official = official[
        (official.method == "full_ood_gated_ptt")
        & (official.split_seed.isin(SEEDS))
    ].copy()
    run_rows = []
    module_rows = []
    evidence_hashes = {}
    row_audit = []

    for seed in SEEDS:
        evidence_dir = args.evidence / "dice_seed{}_all68".format(seed)
        dice_path = evidence_dir / "module_predictions.csv.gz"
        manifest_path = evidence_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="ascii"))
        if int(manifest["seed"]) != seed:
            raise ValueError("Evidence seed mismatch for {}".format(seed))
        if int(manifest["evaluated_target_count"]) != 68:
            raise ValueError("Evidence target count mismatch for {}".format(seed))
        if bool(manifest["target_labels_used_by_method"]):
            raise ValueError("Evidence reports target-label use")
        evidence_hashes[str(seed)] = sha256_file(dice_path)

        modules = CORE.load_modules(dice_path, args.branch, args.run_features, seed)
        if modules[["target_group", "target_dataset"]].drop_duplicates().shape[0] != 68:
            raise ValueError("Merged module evidence does not contain 68 targets")
        for key, frame in modules.groupby(["target_group", "target_dataset"], sort=True):
            prepared = CORE.prepare_target(frame)
            row, score = DART.evaluate_target(prepared, WEIGHT)
            run_rows.append(row)
            identifiers = prepared.target_row_id.astype(int)
            if identifiers.duplicated().any():
                raise ValueError("Duplicate row IDs for seed {} {}/{}".format(seed, *key))
            row_audit.append(
                {
                    "target_group": key[0],
                    "target_dataset": key[1],
                    "split_seed": seed,
                    "rows": len(prepared),
                    "unique_row_ids": int(identifiers.nunique()),
                    "prediction_equal": bool(
                        np.array_equal(
                            (score >= 0.5).astype(int),
                            prepared.anchor_prediction.to_numpy(int),
                        )
                    ),
                }
            )
            for position, module in enumerate(prepared.itertuples(index=False)):
                module_rows.append(
                    {
                        "target_group": key[0],
                        "target_dataset": key[1],
                        "split_seed": seed,
                        "target_row_id": int(module.target_row_id),
                        "anchor_score": float(module.anchor_score),
                        "dice_score": float(module.dice_score),
                        "dart_score": float(score[position]),
                        "anchor_prediction": int(module.anchor_prediction),
                        "dart_prediction": int(score[position] >= 0.5),
                        "label": int(module.label),
                        "labels_joined_after_dart_score": True,
                    }
                )
        print("completed seed {}".format(seed), flush=True)

    runs = pd.DataFrame(run_rows)
    if len(runs) != 680:
        raise ValueError("Expected 680 target-seed runs")
    official_columns = [
        "target_group",
        "target_dataset",
        "split_seed",
        "balanced_accuracy",
        "auc",
        "auc_pr",
        "mcc",
    ]
    check = runs.merge(
        official[official_columns],
        on=["target_group", "target_dataset", "split_seed"],
        how="left",
        suffixes=("_dartfile", "_official"),
        validate="one_to_one",
    )
    if check.balanced_accuracy.isna().any():
        raise ValueError("Missing official anchor rows")
    official_max_error = {}
    for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc"):
        official_max_error[metric] = float(
            np.max(
                np.abs(
                    check["anchor_" + metric].to_numpy(float)
                    - check[metric].to_numpy(float)
                )
            )
        )

    targets = (
        runs.groupby(["target_group", "target_dataset"], as_index=False)[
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
    )
    family = (
        targets.groupby("target_group", as_index=False)
        .agg(
            target_count=("target_dataset", "count"),
            mean_delta_auc=("delta_auc", "mean"),
            mean_delta_auc_pr=("delta_auc_pr", "mean"),
            nonnegative_auc=("delta_auc", lambda values: int((values >= -1e-12).sum())),
            nonnegative_auc_pr=(
                "delta_auc_pr", lambda values: int((values >= -1e-12).sum())
            ),
        )
    )

    p_values = {}
    statistics = []
    for metric in ("auc", "auc_pr"):
        delta = targets["delta_" + metric].to_numpy(float)
        test = wilcoxon(delta, alternative="greater", zero_method="wilcox")
        p_values[metric] = float(test.pvalue)
        lower, upper = bootstrap_ci(delta)
        statistics.append(
            {
                "metric": metric,
                "mean_delta": float(np.mean(delta)),
                "median_delta": float(np.median(delta)),
                "wins": int((delta > 1e-12).sum()),
                "ties": int((np.abs(delta) <= 1e-12).sum()),
                "losses": int((delta < -1e-12).sum()),
                "bootstrap_ci_lower": lower,
                "bootstrap_ci_upper": upper,
                "wilcoxon_statistic": float(test.statistic),
                "wilcoxon_p_raw": float(test.pvalue),
                "cliffs_delta": cliffs_delta(
                    targets["dart_" + metric], targets["anchor_" + metric]
                ),
                "paired_rank_biserial": paired_rank_biserial(delta),
            }
        )
    adjusted = holm_adjust(p_values)
    statistics_frame = pd.DataFrame(statistics)
    statistics_frame["wilcoxon_p_holm"] = statistics_frame.metric.map(adjusted)

    row_audit_frame = pd.DataFrame(row_audit)
    hard_error = float(
        max(runs.delta_balanced_accuracy.abs().max(), runs.delta_mcc.abs().max())
    )
    prediction_equal = bool(row_audit_frame.prediction_equal.all())
    auc_row = statistics_frame[statistics_frame.metric == "auc"].iloc[0]
    auc_pr_row = statistics_frame[statistics_frame.metric == "auc_pr"].iloc[0]
    decision = {
        "mean_delta_auc": float(targets.delta_auc.mean()),
        "mean_delta_auc_pr": float(targets.delta_auc_pr.mean()),
        "nonnegative_auc_targets": int((targets.delta_auc >= -1e-12).sum()),
        "nonnegative_auc_pr_targets": int((targets.delta_auc_pr >= -1e-12).sum()),
        "nonnegative_families_both_metrics": int(
            ((family.mean_delta_auc >= -1e-12) & (family.mean_delta_auc_pr >= -1e-12)).sum()
        ),
        "hard_metric_max_error": hard_error,
        "prediction_vectors_equal": prediction_equal,
        "official_anchor_max_error": official_max_error,
        "criterion_1_auc": bool(targets.delta_auc.mean() >= 0.005),
        "criterion_2_auc_pr": bool(targets.delta_auc_pr.mean() >= 0.010),
        "criterion_3_auc_breadth": bool((targets.delta_auc >= -1e-12).mean() >= 0.60),
        "criterion_4_auc_pr_breadth": bool(
            (targets.delta_auc_pr >= -1e-12).mean() >= 0.60
        ),
        "criterion_5_family_breadth": bool(
            ((family.mean_delta_auc >= -1e-12) & (family.mean_delta_auc_pr >= -1e-12)).sum()
            >= 4
        ),
        "criterion_6_hard_invariance": bool(hard_error <= 1e-12 and prediction_equal),
        "criterion_7_statistics": bool(
            auc_row.wilcoxon_p_holm < 0.05
            and auc_pr_row.wilcoxon_p_holm < 0.05
            and auc_row.bootstrap_ci_lower > 0.0
            and auc_pr_row.bootstrap_ci_lower > 0.0
        ),
        "criterion_8_integrity": bool(
            len(evidence_hashes) == 10
            and len(row_audit_frame) == 680
            and (row_audit_frame.rows == row_audit_frame.unique_row_ids).all()
            and official_max_error["balanced_accuracy"] <= 1e-12
            and official_max_error["mcc"] <= 1e-12
        ),
        "target_labels_used_by_dart_score": False,
        "selected_weight": WEIGHT,
    }
    decision["full68_10seed_gate_passed"] = bool(
        all(value for key, value in decision.items() if key.startswith("criterion_"))
    )

    runs.to_csv(args.output / "run_metrics.csv", index=False)
    targets.to_csv(args.output / "target_means.csv", index=False)
    family.to_csv(args.output / "family_summary.csv", index=False)
    statistics_frame.to_csv(args.output / "statistical_tests.csv", index=False)
    row_audit_frame.to_csv(args.output / "row_id_audit.csv", index=False)
    pd.DataFrame(module_rows).to_csv(
        args.output / "module_predictions.csv.gz", index=False
    )
    with (args.output / "decision.json").open("w", encoding="ascii") as handle:
        json.dump(decision, handle, indent=2, sort_keys=True)
    manifest = {
        "seeds": list(SEEDS),
        "target_count": 68,
        "run_count": 680,
        "weight": WEIGHT,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "evidence_sha256": evidence_hashes,
        "branch_sha256": sha256_file(args.branch),
        "run_features_sha256": sha256_file(args.run_features),
        "official_sha256": sha256_file(args.official),
    }
    with (args.output / "manifest.json").open("w", encoding="ascii") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    print(statistics_frame.to_string(index=False))
    print(family.to_string(index=False))
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
