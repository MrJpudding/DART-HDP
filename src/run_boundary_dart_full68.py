from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


ROOT = Path(__file__).resolve().parent.parent
PACE_ROOT = Path(r"C:\Users\11745\Desktop\PACE-HDP-Research-20260805")
SEARCH_PATH = ROOT / "src" / "run_boundary_dart_search.py"
OPERATIONAL_PATH = ROOT / "src" / "analyze_operational_ranking.py"
EVIDENCE = ROOT / "results" / "evidence"
OUTPUT = ROOT / "results" / "trust_region_dart_full68_10seed"
SEARCH_DECISION = ROOT / "results" / "boundary_dart_search" / "decision.json"
CURRENT_DART = ROOT / "results" / "dart_full68_10seed" / "target_means.csv"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260805
SELECTED_NAME = "trust_half"
GAMMA = 0.0
CAP = 0.50


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CORE = load_module("pace_core", PACE_ROOT / "src" / "run_pace_stage1.py")
SEARCH = load_module("boundary_search", SEARCH_PATH)
OPERATIONAL = load_module("operational", OPERATIONAL_PATH)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_ci(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    sampled = rng.choice(
        values,
        size=(BOOTSTRAP_REPLICATES, len(values)),
        replace=True,
    ).mean(axis=1)
    lower, upper = np.quantile(sampled, [0.025, 0.975])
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


def holm_adjust(values):
    ordered = sorted(values, key=values.get)
    adjusted = {}
    running = 0.0
    total = len(ordered)
    for index, name in enumerate(ordered):
        value = min(1.0, (total - index) * float(values[name]))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    search_decision = json.loads(SEARCH_DECISION.read_text(encoding="ascii"))
    if search_decision.get("selected_candidate") != SELECTED_NAME:
        raise ValueError("Trust-region candidate was not selected")
    if not search_decision.get("continue_to_full68_10seed"):
        raise ValueError("Search protocol did not authorize the full run")

    run_rows = []
    module_rows = []
    operational_rows = []
    evidence_hashes = {}
    for seed in SEEDS:
        evidence_path = (
            EVIDENCE
            / "dice_seed{}_all68".format(seed)
            / "module_predictions.csv.gz"
        )
        evidence_hashes[str(seed)] = sha256_file(evidence_path)
        modules = CORE.load_modules(
            evidence_path, CORE.BRANCH, CORE.RUN_FEATURES, seed
        )
        if modules[["target_group", "target_dataset"]].drop_duplicates().shape[0] != 68:
            raise ValueError("Evidence scope mismatch for seed {}".format(seed))
        for key, frame in modules.groupby(
            ["target_group", "target_dataset"], sort=True
        ):
            prepared = CORE.prepare_target(frame)
            row, score = SEARCH.evaluate_frame(
                prepared, (SELECTED_NAME, GAMMA, CAP)
            )
            run_rows.append(row)
            labels = prepared.label.to_numpy(int)
            anchor_metrics = OPERATIONAL.ranking_metrics(
                labels, prepared.anchor_score.to_numpy(float)
            )
            candidate_metrics = OPERATIONAL.ranking_metrics(labels, score)
            operational = {
                "target_group": key[0],
                "target_dataset": key[1],
                "split_seed": int(seed),
            }
            for metric in (
                "ndcg",
                "ifa",
                "precision_at_10",
                "recall_at_10",
                "precision_at_20",
                "recall_at_20",
            ):
                operational["anchor_" + metric] = anchor_metrics[metric]
                operational["candidate_" + metric] = candidate_metrics[metric]
                raw_delta = candidate_metrics[metric] - anchor_metrics[metric]
                operational["delta_" + metric] = (
                    -raw_delta if metric == "ifa" else raw_delta
                )
            operational_rows.append(operational)

            identifiers = prepared.target_row_id.to_numpy(int)
            if len(np.unique(identifiers)) != len(identifiers):
                raise ValueError("Duplicate row identifiers")
            for position, module in enumerate(prepared.itertuples(index=False)):
                module_rows.append(
                    {
                        "target_group": key[0],
                        "target_dataset": key[1],
                        "split_seed": int(seed),
                        "target_row_id": int(module.target_row_id),
                        "anchor_score": float(module.anchor_score),
                        "dice_score": float(module.dice_score),
                        "trust_region_dart_score": float(score[position]),
                        "anchor_prediction": int(module.anchor_prediction),
                        "trust_region_dart_prediction": int(score[position] >= 0.5),
                        "label": int(module.label),
                        "labels_joined_after_score": True,
                    }
                )
        print("completed seed {}".format(seed), flush=True)

    runs = pd.DataFrame(run_rows)
    modules = pd.DataFrame(module_rows)
    operational_runs = pd.DataFrame(operational_rows)
    if len(runs) != 680:
        raise ValueError("Expected 680 trust-region runs")
    if not np.array_equal(
        modules.anchor_prediction.to_numpy(int),
        modules.trust_region_dart_prediction.to_numpy(int),
    ):
        raise ValueError("Trust-region DART changed anchor predictions")

    target_columns = [
        "anchor_balanced_accuracy",
        "candidate_balanced_accuracy",
        "delta_balanced_accuracy",
        "anchor_auc",
        "candidate_auc",
        "delta_auc",
        "anchor_auc_pr",
        "candidate_auc_pr",
        "delta_auc_pr",
        "anchor_mcc",
        "candidate_mcc",
        "delta_mcc",
    ]
    targets = runs.groupby(
        ["target_group", "target_dataset"], as_index=False
    )[target_columns].mean()
    family = targets.groupby("target_group", as_index=False).agg(
        target_count=("target_dataset", "count"),
        mean_delta_auc=("delta_auc", "mean"),
        mean_delta_auc_pr=("delta_auc_pr", "mean"),
        nonnegative_auc=("delta_auc", lambda values: int((values >= -1e-12).sum())),
        nonnegative_auc_pr=("delta_auc_pr", lambda values: int((values >= -1e-12).sum())),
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
    statistics = pd.DataFrame(statistics)
    adjusted = holm_adjust(p_values)
    statistics["wilcoxon_p_holm"] = statistics.metric.map(adjusted)

    operational_columns = [
        column
        for column in operational_runs.columns
        if column not in {"target_group", "target_dataset", "split_seed"}
    ]
    operational_targets = operational_runs.groupby(
        ["target_group", "target_dataset"], as_index=False
    )[operational_columns].mean()
    operational_summary = []
    for metric in (
        "ndcg",
        "ifa",
        "precision_at_10",
        "recall_at_10",
        "precision_at_20",
        "recall_at_20",
    ):
        delta = operational_targets["delta_" + metric].to_numpy(float)
        lower, upper = bootstrap_ci(delta)
        nonzero = delta[np.abs(delta) > 1e-15]
        test = wilcoxon(nonzero, alternative="two-sided") if len(nonzero) else None
        operational_summary.append(
            {
                "metric": metric,
                "anchor_mean": float(operational_targets["anchor_" + metric].mean()),
                "candidate_mean": float(operational_targets["candidate_" + metric].mean()),
                "mean_improvement": float(delta.mean()),
                "wins": int((delta > 1e-12).sum()),
                "ties": int((np.abs(delta) <= 1e-12).sum()),
                "losses": int((delta < -1e-12).sum()),
                "bootstrap_ci_lower": lower,
                "bootstrap_ci_upper": upper,
                "wilcoxon_p_two_sided": float(test.pvalue) if test else 1.0,
                "paired_rank_biserial": paired_rank_biserial(delta),
            }
        )
    operational_summary = pd.DataFrame(operational_summary)

    current = pd.read_csv(CURRENT_DART)
    current_losses = {
        "auc": int((current.delta_auc < -1e-12).sum()),
        "auc_pr": int((current.delta_auc_pr < -1e-12).sum()),
    }
    new_losses = {
        "auc": int((targets.delta_auc < -1e-12).sum()),
        "auc_pr": int((targets.delta_auc_pr < -1e-12).sum()),
    }
    hard_error = float(
        max(runs.delta_balanced_accuracy.abs().max(), runs.delta_mcc.abs().max())
    )
    decision = {
        "selected_candidate": SELECTED_NAME,
        "gamma": GAMMA,
        "cap": CAP,
        "mean_delta_auc": float(targets.delta_auc.mean()),
        "mean_delta_auc_pr": float(targets.delta_auc_pr.mean()),
        "current_dart_losses": current_losses,
        "trust_region_losses": new_losses,
        "hard_metric_max_error": hard_error,
        "prediction_vectors_equal": True,
        "criterion_1_auc": bool(targets.delta_auc.mean() >= 0.007),
        "criterion_2_auc_pr": bool(targets.delta_auc_pr.mean() >= 0.016),
        "criterion_3_loss_counts_not_worse": bool(
            new_losses["auc"] <= current_losses["auc"]
            and new_losses["auc_pr"] <= current_losses["auc_pr"]
        ),
        "criterion_4_at_least_one_loss_reduced": bool(
            new_losses["auc"] < current_losses["auc"]
            or new_losses["auc_pr"] < current_losses["auc_pr"]
        ),
        "criterion_5_hard_invariance": bool(hard_error <= 1e-12),
        "criterion_6_coverage": bool(len(runs) == 680 and len(targets) == 68),
        "target_labels_used_by_score": False,
    }
    decision["full_gate_passed"] = bool(
        all(
            value
            for key, value in decision.items()
            if key.startswith("criterion_")
        )
    )

    runs.to_csv(OUTPUT / "run_metrics.csv", index=False)
    targets.to_csv(OUTPUT / "target_means.csv", index=False)
    family.to_csv(OUTPUT / "family_summary.csv", index=False)
    statistics.to_csv(OUTPUT / "statistical_tests.csv", index=False)
    modules.to_csv(OUTPUT / "module_predictions.csv.gz", index=False)
    operational_runs.to_csv(OUTPUT / "operational_run_metrics.csv", index=False)
    operational_targets.to_csv(OUTPUT / "operational_target_means.csv", index=False)
    operational_summary.to_csv(OUTPUT / "operational_statistics.csv", index=False)
    (OUTPUT / "decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "seeds": list(SEEDS),
                "target_count": 68,
                "run_count": 680,
                "selected_candidate": SELECTED_NAME,
                "gamma": GAMMA,
                "cap": CAP,
                "evidence_sha256": evidence_hashes,
                "search_decision_sha256": sha256_file(SEARCH_DECISION),
                "script_sha256": sha256_file(Path(__file__)),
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
    print(family.to_string(index=False))
    print(operational_summary.to_string(index=False))
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
