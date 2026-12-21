from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "results" / "strict_product_line_excluded"
PANEL = ROOT / "results" / "boundary_dart_search" / "confirmation_targets.csv"
OUTPUT = ROOT / "results" / "ccfa_completion" / "confirmation_35x10"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
BOOTSTRAP_SEED = 20260813
BOOTSTRAP_REPLICATES = 10000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def product_line(group: str, dataset: str) -> str:
    if group == "PROMISE":
        name = "xerces" if dataset == "xerces-init" else dataset.split("-", 1)[0]
        return f"PROMISE/{name}"
    return f"{group}/{dataset}"


def bootstrap_ci(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    draws = rng.choice(
        values,
        size=(BOOTSTRAP_REPLICATES, len(values)),
        replace=True,
    ).mean(axis=1)
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def rank_biserial(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.abs(values) > 1e-15]
    if not len(values):
        return 0.0
    ranks = rankdata(np.abs(values), method="average")
    return float((ranks[values > 0].sum() - ranks[values < 0].sum()) / ranks.sum())


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(PANEL)[["target_group", "target_dataset"]].drop_duplicates()
    if len(panel) != 35:
        raise ValueError(f"Expected 35 frozen confirmation targets, found {len(panel)}")
    panel_keys = set(map(tuple, panel.to_records(index=False)))

    run_frames = []
    module_frames = []
    manifests = []
    for seed in SEEDS:
        directory = INPUT / f"seed{seed}"
        run_path = directory / "run_metrics.csv"
        module_path = directory / "module_predictions.csv.gz"
        decision_path = directory / "decision.json"
        manifest_path = directory / "manifest.json"
        required = [run_path, module_path, decision_path, manifest_path]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing strict artifact: " + ", ".join(missing))

        runs = pd.read_csv(run_path)
        runs = runs[
            runs.apply(
                lambda row: (row.target_group, row.target_dataset) in panel_keys,
                axis=1,
            )
        ].copy()
        if len(runs) != 35 or set(runs.split_seed.astype(int)) != {seed}:
            raise ValueError(f"Confirmation scope mismatch for seed {seed}")
        if not bool((runs.target_partition_uses_labels == False).all()):
            raise ValueError(f"Target-label split flag failed for seed {seed}")
        if not bool((runs.source_selection_uses_target_labels == False).all()):
            raise ValueError(f"Target-label source-selection flag failed for seed {seed}")
        if not bool((runs.same_product_line_sources_excluded == True).all()):
            raise ValueError(f"Product-line exclusion flag failed for seed {seed}")
        run_frames.append(runs)

        modules = pd.read_csv(module_path)
        modules = modules[
            modules.apply(
                lambda row: (row.target_group, row.target_dataset) in panel_keys,
                axis=1,
            )
        ].copy()
        if len(modules) == 0 or set(modules.split_seed.astype(int)) != {seed}:
            raise ValueError(f"Confirmation module scope mismatch for seed {seed}")
        if not bool(modules.labels_joined_after_all_scores.astype(bool).all()):
            raise ValueError(f"Label-join guard failed for seed {seed}")
        if not np.array_equal(
            modules.anchor_prediction.to_numpy(int),
            modules.dart_prediction.to_numpy(int),
        ):
            raise ValueError(f"Decision vector changed for seed {seed}")
        module_frames.append(modules)

        decision = json.loads(decision_path.read_text(encoding="ascii"))
        if not decision["prediction_vectors_equal"] or decision["hard_metric_max_error"] != 0.0:
            raise ValueError(f"Stored decision invariant failed for seed {seed}")
        manifests.append(json.loads(manifest_path.read_text(encoding="ascii")))

    runs = pd.concat(run_frames, ignore_index=True)
    modules = pd.concat(module_frames, ignore_index=True)
    if len(runs) != 350:
        raise ValueError(f"Expected 350 confirmation target-seed rows, found {len(runs)}")
    if runs[["target_group", "target_dataset", "split_seed"]].drop_duplicates().shape[0] != 350:
        raise ValueError("Duplicate or missing target-seed confirmation rows")

    numeric_columns = [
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
    targets = runs.groupby(["target_group", "target_dataset"], as_index=False)[numeric_columns].mean()
    targets["product_line"] = [
        product_line(group, dataset)
        for group, dataset in zip(targets.target_group, targets.target_dataset)
    ]
    products = targets.groupby("product_line", as_index=False)[["delta_auc", "delta_auc_pr"]].mean()

    statistics = []
    for metric in ("auc", "auc_pr"):
        values = targets[f"delta_{metric}"].to_numpy(float)
        product_values = products[f"delta_{metric}"].to_numpy(float)
        test = wilcoxon(values, alternative="two-sided", zero_method="wilcox")
        statistics.append(
            {
                "metric": metric,
                "target_count": len(values),
                "product_line_count": len(product_values),
                "mean_delta": float(values.mean()),
                "median_delta": float(np.median(values)),
                "wins": int((values > 1e-12).sum()),
                "ties": int((np.abs(values) <= 1e-12).sum()),
                "losses": int((values < -1e-12).sum()),
                "target_bootstrap_ci_lower": bootstrap_ci(values)[0],
                "target_bootstrap_ci_upper": bootstrap_ci(values)[1],
                "product_line_bootstrap_ci_lower": bootstrap_ci(product_values)[0],
                "product_line_bootstrap_ci_upper": bootstrap_ci(product_values)[1],
                "wilcoxon_p_two_sided": float(test.pvalue),
                "paired_rank_biserial": rank_biserial(values),
            }
        )

    hard_columns = ["delta_balanced_accuracy", "delta_mcc"]
    hard_error = float(runs[hard_columns].abs().to_numpy().max())
    script_hashes = {str(seed): manifests[index]["script_sha256"] for index, seed in enumerate(SEEDS)}
    if len(set(script_hashes.values())) != 1:
        raise ValueError("Strict script hash changed across confirmation seeds")

    decision = {
        "panel": "confirmation_35",
        "target_count": 35,
        "seed_count": 10,
        "run_count": int(len(runs)),
        "seeds": list(SEEDS),
        "development_targets_excluded": True,
        "target_labels_used_by_scores": False,
        "labels_joined_after_scores": bool(modules.labels_joined_after_all_scores.astype(bool).all()),
        "hard_metric_max_error": hard_error,
        "prediction_vectors_equal": bool(
            np.array_equal(
                modules.anchor_prediction.to_numpy(int),
                modules.dart_prediction.to_numpy(int),
            )
        ),
        "same_product_line_sources_excluded": bool(
            (runs.same_product_line_sources_excluded == True).all()
        ),
        "script_hashes": script_hashes,
    }
    decision["integrity_passed"] = bool(
        decision["target_count"] == 35
        and decision["seed_count"] == 10
        and decision["run_count"] == 350
        and decision["hard_metric_max_error"] == 0.0
        and decision["prediction_vectors_equal"]
        and decision["same_product_line_sources_excluded"]
        and decision["labels_joined_after_scores"]
    )

    runs.to_csv(OUTPUT / "run_metrics.csv", index=False)
    targets.to_csv(OUTPUT / "target_means.csv", index=False)
    products.to_csv(OUTPUT / "product_line_means.csv", index=False)
    modules.to_csv(OUTPUT / "module_predictions.csv.gz", index=False)
    pd.DataFrame(statistics).to_csv(OUTPUT / "statistics.csv", index=False)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="ascii")
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "panel": "confirmation_35",
                "panel_source_sha256": sha256(PANEL),
                "seeds": list(SEEDS),
                "target_count": 35,
                "run_count": 350,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "source_manifests": manifests,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )
    print(json.dumps({"decision": decision, "statistics": statistics}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
