"""
run_strict_external_baselines.py  (v2, DSH+Codex co-designed)

Strict-protocol-matched external HDP baseline panel.

Protocol (identical to the strict DART rerun):
  - row-identifier 70/30 label-free split, reproduced deterministically from
    sklearn train_test_split(arange(n), test_size=0.3, random_state=seed)
    (verified to reproduce results/strict_product_line_excluded seed* eval rows)
  - source pool: the exact selected sources and ensemble weights recorded in
    results/strict_product_line_excluded/seed*/selected_sources.csv
  - target labels joined only after scores are locked
  - baseline implementations: same local implementations used by the 20-method
    archive (project7/scripts/unified_transfer_baseline_comparison.py),
    executed under the strict protocol with the archive's frozen defaults

Methods: TCA-LR, CORAL-LR, GFK-LR, SA-LR, JDA-LR, HDP-aligned LR (raw), CLAMI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = Path(
    r"C:\Users\11745\Documents\Codex\2026-07-28"
    r"\outputs-project7-resume-prompt-md\work\tac_tbts_experiment"
)
TARGET_DATA = EXPERIMENT / "data_ccfa_scope" / "normalized"
SOURCE_DATA = EXPERIMENT / "data_expanded"
PROJECT7_SCRIPTS = Path(r"C:\Users\11745\Desktop\project7\scripts")
STRICT = ROOT / "results" / "strict_product_line_excluded"
OUTPUT = ROOT / "results" / "ccfa_completion" / "strict_external_baselines"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
PCA_VARIANCE = 0.95
SHRINKAGE = 0.001
DA_REG = 1.0
DA_ITERATIONS = 5

sys.path.insert(0, str(PROJECT7_SCRIPTS))
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import eigh  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

import unified_transfer_baseline_comparison as UBC  # noqa: E402

# The archive module raises on convergence warnings; for the strict panel we
# keep the same solvers but do not treat non-convergence as a hard error.
warnings.filterwarnings("default", category=ConvergenceWarning)

EPS = 1e-9


def mmd_matrix_f32(ns, nt):
    """float32 MMD matrix; values 1/n^2 and -1/(ns*nt) are exact in float32."""
    total = ns + nt
    matrix = np.zeros((total, total), dtype=np.float32)
    matrix[:ns, :ns] = np.float32(1.0 / max(ns * ns, 1))
    matrix[ns:, ns:] = np.float32(1.0 / max(nt * nt, 1))
    matrix[:ns, ns:] = np.float32(-1.0 / max(ns * nt, 1))
    matrix[ns:, :ns] = np.float32(-1.0 / max(ns * nt, 1))
    norm = float(np.linalg.norm(matrix, ord="fro"))
    return matrix / np.float32(max(norm, EPS))


def conditional_mmd_matrix_f32(source_y, target_pseudo_y):
    ns = len(source_y)
    nt = len(target_pseudo_y)
    total = ns + nt
    matrix = np.zeros((total, total), dtype=np.float32)
    for label in [0, 1]:
        source_idx = np.where(source_y == label)[0]
        target_idx = np.where(target_pseudo_y == label)[0] + ns
        if len(source_idx) == 0 or len(target_idx) == 0:
            continue
        matrix[np.ix_(source_idx, source_idx)] += np.float32(1.0 / max(len(source_idx) ** 2, 1))
        matrix[np.ix_(target_idx, target_idx)] += np.float32(1.0 / max(len(target_idx) ** 2, 1))
        cross = np.float32(-1.0 / max(len(source_idx) * len(target_idx), 1))
        matrix[np.ix_(source_idx, target_idx)] += cross
        matrix[np.ix_(target_idx, source_idx)] += cross
    norm = float(np.linalg.norm(matrix, ord="fro"))
    if norm <= EPS:
        return matrix
    return matrix / np.float32(norm)


def linear_da_projection_f32(source_x, target_train_x, *, dim, reg, conditional=None, conditional_weight=1.0):
    """Archive linear_da_projection with float32 centering matrix (memory-safe)."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    combined = scaler.fit_transform(np.vstack([source_x, target_train_x]))
    ns = len(source_x)
    nt = len(target_train_x)
    m = mmd_matrix_f32(ns, nt)
    if conditional is not None:
        m = (1.0 - conditional_weight) * m + conditional_weight * conditional
    h = np.eye(ns + nt, dtype=np.float32) - np.ones((ns + nt, ns + nt), dtype=np.float32) / np.float32(max(ns + nt, 1))
    a = combined.T @ m @ combined + reg * np.eye(combined.shape[1], dtype=np.float32)
    b = combined.T @ h @ combined + reg * np.eye(combined.shape[1], dtype=np.float32)
    values, vectors = eigh((a + a.T) / 2.0, (b + b.T) / 2.0)
    order = np.argsort(values)
    projection = vectors[:, order[:dim]]
    return scaler, projection


# patch the archive module globals (looked up at call time by the baseline fns)
UBC.mmd_matrix = mmd_matrix_f32
UBC.conditional_mmd_matrix = conditional_mmd_matrix_f32
UBC.linear_da_projection = linear_da_projection_f32

from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)


def metric_row(y_eval, prob, pred):
    return {
        "auc": float(roc_auc_score(y_eval, prob)),
        "auc_pr": float(average_precision_score(y_eval, prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_eval, pred)),
        "mcc": float(matthews_corrcoef(y_eval, pred)),
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_target(group, dataset):
    path = TARGET_DATA / group / f"{dataset}.csv"
    frame = pd.read_csv(path)
    labels = frame["label"].astype(int).to_numpy()
    features = frame.drop(columns=["label"])
    return features, labels


def load_source(group, dataset):
    for path in sorted(SOURCE_DATA.rglob("*.csv")):
        if path.parent.name == group and path.stem == dataset:
            frame = pd.read_csv(path)
            return frame.drop(columns=["label"]), frame["label"].astype(int).to_numpy()
    raise FileNotFoundError(f"source {group}/{dataset} not found in {SOURCE_DATA}")


def eval_split(n, seed):
    _, evaluation = train_test_split(
        np.arange(n, dtype=int),
        test_size=0.3,
        random_state=int(seed),
        shuffle=True,
    )
    return np.asarray(evaluation)


def run_target_seed(group, dataset, seed, methods):
    features, labels = load_target(group, dataset)
    evaluation = eval_split(len(features), seed)
    adaptation = np.array(sorted(set(range(len(features))) - set(evaluation.tolist())))
    Xa = features.iloc[adaptation]
    Xe = features.iloc[evaluation]
    y_eval = labels[evaluation]

    sel = pd.read_csv(STRICT / f"seed{seed}" / "selected_sources.csv")
    src = sel[(sel.target_group == group) & (sel.target_dataset == dataset)]
    if len(src) == 0:
        return []
    source_parts, source_labels, source_weights = [], [], []
    for _, srow in src.iterrows():
        Xs, ys = load_source(srow.source_group, srow.source_dataset)
        aligned = UBC.align_source_to_target(Xs, Xa).to_numpy(dtype=float)
        source_parts.append(aligned)
        source_labels.append(ys)
        source_weights.append(float(srow.ensemble_weight))
    pooled_x = np.vstack(source_parts)
    pooled_y = np.concatenate(source_labels)
    pooled_w = np.concatenate(
        [np.full(len(y), w, dtype=float) for y, w in zip(source_labels, source_weights)]
    )
    train_values = Xa.to_numpy(dtype=float)
    test_values = Xe.to_numpy(dtype=float)

    rows = []
    for method in methods:
        try:
            if method == "CORAL-LR":
                prob, _it, _cv = UBC.coral_probability(
                    pooled_x, pooled_y, pooled_w, train_values, test_values, SHRINKAGE
                )
            elif method == "TCA-LR":
                prob, _it, _cv, _dim = UBC.tca_probability(
                    pooled_x, pooled_y, pooled_w, train_values, test_values,
                    pca_variance=PCA_VARIANCE, reg=DA_REG,
                )
            elif method == "GFK-LR":
                prob, _it, _cv, _dim = UBC.gfk_probability(
                    pooled_x, pooled_y, pooled_w, train_values, test_values,
                    pca_variance=PCA_VARIANCE,
                )
            elif method == "SA-LR":
                prob, _it, _cv, _dim = UBC.sa_probability(
                    pooled_x, pooled_y, pooled_w, train_values, test_values,
                    pca_variance=PCA_VARIANCE,
                )
            elif method == "JDA-LR":
                prob, _it, _cv, _dim = UBC.jda_bda_probability(
                    pooled_x, pooled_y, pooled_w, train_values, test_values,
                    pca_variance=PCA_VARIANCE, reg=DA_REG,
                    iterations=DA_ITERATIONS, conditional_weight=1.0,
                )
            elif method == "HDP-aligned-LR":
                # archive-consistent: scale before LR (raw_classifier_probability)
                from sklearn.preprocessing import StandardScaler

                scaler = StandardScaler()
                train_x = scaler.fit_transform(pooled_x)
                test_z = scaler.transform(test_values)
                prob, _it, _cv = UBC.fit_lr_probability(
                    train_x, pooled_y, pooled_w, test_z, max_iter=20000
                )
            elif method == "CLAMI":
                prob, _prev, _it, _cv = UBC.clami_probability(Xa, Xe)
            else:
                raise ValueError(f"unknown method {method}")
            prob = np.clip(prob, 1e-9, 1.0 - 1e-9)
            pred = (prob >= 0.5).astype(int)
            row = {
                "target_group": group,
                "target_dataset": dataset,
                "split_seed": seed,
                "method": method,
                "eval_count": int(len(y_eval)),
                "target_row_id": ",".join(map(str, Xe.index.tolist())),
            }
            row.update(metric_row(y_eval, prob, pred))
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {group}/{dataset} seed{seed} {method}: {exc}", flush=True)
    return rows


def worker(args):
    group, dataset, seed, methods = args
    return run_target_seed(group, dataset, seed, methods)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", default="11,23,37,42,53,67,79,89,101,113")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--failed-only", action="store_true")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    methods = ["TCA-LR", "CORAL-LR", "GFK-LR", "SA-LR", "JDA-LR", "HDP-aligned-LR", "CLAMI"]

    targets = pd.concat(
        [pd.read_csv(STRICT / f"seed{seed}" / "selected_sources.csv")[["target_group", "target_dataset"]]
         for seed in seeds]
    ).drop_duplicates()
    if args.smoke:
        targets = targets.head(2)

    jobs = [(g, d, seed, methods) for g, d in targets.itertuples(index=False) for seed in seeds]

    existing = set()
    if args.failed_only and (OUTPUT / "run_metrics.csv").exists():
        prev = pd.read_csv(OUTPUT / "run_metrics.csv")
        existing = set(
            zip(prev.target_group, prev.target_dataset, prev.split_seed, prev.method)
        )
        missing = {}
        for g, d in targets.itertuples(index=False):
            for seed in seeds:
                miss = [m for m in methods if (g, d, seed, m) not in existing]
                if miss:
                    missing[(g, d, seed)] = miss
        jobs = [(g, d, seed, miss) for (g, d, seed), miss in missing.items()]
        print(f"failed-only mode: {len(jobs)} target-seed combos, {sum(len(v) for v in missing.values())} missing runs", flush=True)

    results = []
    workers = 1 if args.failed_only else args.workers
    with mp.Pool(workers) as pool:
        for batch in pool.imap_unordered(worker, jobs, chunksize=1):
            results.extend(batch)

    if args.failed_only and (OUTPUT / "run_metrics.csv").exists():
        prev = pd.read_csv(OUTPUT / "run_metrics.csv")
        runs = pd.concat([prev, pd.DataFrame(results)], ignore_index=True)
        runs = runs.drop_duplicates(
            subset=["target_group", "target_dataset", "split_seed", "method"], keep="last"
        )
    else:
        runs = pd.DataFrame(results)
    runs = runs.sort_values(["target_group", "target_dataset", "split_seed", "method"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUTPUT / "run_metrics.csv", index=False)

    metric_cols = ["auc", "auc_pr", "balanced_accuracy", "mcc"]
    targets_mean = runs.groupby(["target_group", "target_dataset", "method"], as_index=False)[metric_cols].mean()
    targets_mean.to_csv(OUTPUT / "target_means.csv", index=False)
    summary = runs.groupby("method", as_index=False)[metric_cols].mean()
    summary.to_csv(OUTPUT / "method_summary.csv", index=False)

    print(summary.to_string(index=False))
    manifest = {
        "seeds": seeds,
        "methods": methods,
        "smoke": bool(args.smoke),
        "run_count": int(len(runs)),
        "target_count": int(targets.shape[0]),
        "params": {"pca_variance": PCA_VARIANCE, "shrinkage": SHRINKAGE, "da_reg": DA_REG, "da_iterations": DA_ITERATIONS},
        "strict_input_hash": sha256_file(STRICT / f"seed{seeds[0]}" / "module_predictions.csv.gz"),
        "selected_sources_hash": sha256_file(STRICT / f"seed{seeds[0]}" / "selected_sources.csv"),
        "runner_sha256": sha256_file(Path(__file__)),
        "fixed_selected_sources": True,
        "baseline_implementations": "project7/scripts/unified_transfer_baseline_comparison.py (same local ports as 20-method archive)",
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    mp.freeze_support()
    main()
