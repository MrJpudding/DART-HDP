from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "results" / "strict_product_line_excluded"
OUTPUT = ROOT / "results" / "ccfa_completion" / "strict_product_line_excluded_10seed"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_REPLICATES = 10000


def product_line(group, dataset):
    dataset = str(dataset)
    if group == "PROMISE":
        return "PROMISE/" + ("xerces" if dataset == "xerces-init" else dataset.split("-", 1)[0])
    return str(group) + "/" + dataset


def bootstrap_ci(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    draws = rng.choice(values, size=(BOOTSTRAP_REPLICATES, len(values)), replace=True).mean(axis=1)
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def rank_biserial(values):
    values = np.asarray(values, dtype=float)
    values = values[np.abs(values) > 1e-15]
    if not len(values):
        return 0.0
    ranks = rankdata(np.abs(values), method="average")
    return float((ranks[values > 0].sum() - ranks[values < 0].sum()) / ranks.sum())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    manifests = []
    for seed in SEEDS:
        directory = INPUT / f"seed{seed}"
        required = [directory / "run_metrics.csv", directory / "module_predictions.csv.gz", directory / "decision.json", directory / "manifest.json"]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing strict artifacts: " + ", ".join(missing))
        frame = pd.read_csv(required[0])
        if len(frame) != 68 or set(frame.split_seed.astype(int)) != {seed}:
            raise ValueError(f"Incomplete strict metrics for seed {seed}")
        decision = json.loads(required[2].read_text(encoding="ascii"))
        manifest = json.loads(required[3].read_text(encoding="ascii"))
        if not decision["prediction_vectors_equal"] or decision["hard_metric_max_error"] != 0.0:
            raise ValueError(f"Decision invariance failed for seed {seed}")
        if not decision.get("same_product_line_sources_excluded", False):
            raise ValueError(f"Product-line exclusion was not active for seed {seed}")
        if manifest["script_sha256"] != manifests[0]["script_sha256"] if manifests else False:
            raise ValueError("Strict script hash changed across seeds")
        rows.append(frame)
        manifests.append(manifest)

    runs = pd.concat(rows, ignore_index=True)
    targets = runs.groupby(["target_group", "target_dataset"], as_index=False).mean(numeric_only=True)
    targets["product_line"] = [product_line(g, d) for g, d in zip(targets.target_group, targets.target_dataset)]
    products = targets.groupby("product_line", as_index=False)[["delta_auc", "delta_auc_pr"]].mean()

    statistics = {}
    for metric in ("delta_auc", "delta_auc_pr"):
        values = targets[metric].to_numpy(float)
        nonzero = values[np.abs(values) > 1e-15]
        test = wilcoxon(nonzero, alternative="two-sided") if len(nonzero) else None
        product_values = products[metric].to_numpy(float)
        statistics[metric] = {
            "mean": float(values.mean()), "median": float(np.median(values)),
            "target_bootstrap_ci": bootstrap_ci(values),
            "product_line_bootstrap_ci": bootstrap_ci(product_values),
            "wins": int((values > 1e-12).sum()), "ties": int((np.abs(values) <= 1e-12).sum()), "losses": int((values < -1e-12).sum()),
            "wilcoxon_p_two_sided": float(test.pvalue) if test else 1.0,
            "paired_rank_biserial": rank_biserial(values),
        }

    decision = {
        "target_count": 68, "seed_count": 10, "run_count": int(len(runs)),
        "prediction_invariance": bool((runs.delta_balanced_accuracy.abs().max() == 0.0) and (runs.delta_mcc.abs().max() == 0.0)),
        "mean_delta_auc_positive": bool(statistics["delta_auc"]["mean"] > 0.0),
        "mean_delta_auc_pr_positive": bool(statistics["delta_auc_pr"]["mean"] > 0.0),
        "product_line_auc_pr_ci_positive": bool(statistics["delta_auc_pr"]["product_line_bootstrap_ci"][0] > 0.0),
        "same_product_line_sources_excluded": True,
    }
    decision["strict_scale_gate_passed"] = bool(all(value for key, value in decision.items() if key not in {"target_count", "seed_count", "run_count"}))

    runs.to_csv(OUTPUT / "run_metrics.csv", index=False)
    targets.to_csv(OUTPUT / "target_means.csv", index=False)
    products.to_csv(OUTPUT / "product_line_means.csv", index=False)
    (OUTPUT / "statistics.json").write_text(json.dumps(statistics, indent=2, sort_keys=True) + "\n", encoding="ascii")
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="ascii")
    (OUTPUT / "manifest.json").write_text(json.dumps({"seeds": SEEDS, "source_manifests": manifests, "run_metric_hashes": {str(seed): sha256(INPUT / f"seed{seed}" / "run_metrics.csv") for seed in SEEDS}}, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps({"decision": decision, "statistics": statistics}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
