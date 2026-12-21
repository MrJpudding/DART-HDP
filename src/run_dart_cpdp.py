from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = Path(
    r"C:\Users\11745\Documents\Codex\2026-07-28"
    r"\outputs-project7-resume-prompt-md\work\tac_tbts_experiment"
)
CPDP_RUNNER = EXPERIMENT / "mscpdp_python_ports.py"
TENDENCY_RUNNER = EXPERIMENT / "run_target_tendency_family_experiment.py"

METHODS = (
    "CFPS_py_port",
    "eCPDP_py_port",
    "CAMEL_py_port",
    "TCAplus_py_port",
    "BFilterNB_py_port",
    "BurakMHD_py_port",
)
WEIGHT = 0.75


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


CPDP = load_module("dart_cpdp_mscpdp_ports", CPDP_RUNNER)
TENDENCY = load_module("dart_cpdp_target_tendency", TENDENCY_RUNNER)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) <= 1:
        return np.full(len(values), 0.5, dtype=float)
    return (rankdata(values, method="average") - 1.0) / (len(values) - 1.0)


def dart_score(anchor_score: np.ndarray, transfer_score: np.ndarray, anchor_prediction: np.ndarray) -> np.ndarray:
    anchor_score = np.asarray(anchor_score, dtype=float)
    transfer_score = np.asarray(transfer_score, dtype=float)
    anchor_prediction = np.asarray(anchor_prediction, dtype=int)
    score = np.empty(len(anchor_prediction), dtype=float)
    for block in (0, 1):
        mask = anchor_prediction == block
        if not np.any(mask):
            continue
        anchor_rank = rank01(anchor_score[mask])
        transfer_rank = rank01(transfer_score[mask])
        refined = rank01((1.0 - WEIGHT) * anchor_rank + WEIGHT * transfer_rank)
        score[mask] = 0.499 * refined if block == 0 else 0.501 + 0.499 * refined
    if not np.array_equal((score >= 0.5).astype(int), anchor_prediction):
        raise ValueError("DART changed the anchor decision partition")
    return score


def metric_row(labels: np.ndarray, score: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    score = np.clip(np.asarray(score, dtype=float), 1e-9, 1.0 - 1e-9)
    prediction = (score >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    pd_value = tp / (tp + fn) if tp + fn else 0.0
    pf_value = fp / (fp + tn) if fp + tn else 0.0
    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "accuracy": float(accuracy_score(labels, prediction)),
        "auc": float(roc_auc_score(labels, score)) if len(np.unique(labels)) == 2 else np.nan,
        "auc_pr": float(average_precision_score(labels, score)) if len(np.unique(labels)) == 2 else np.nan,
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, prediction)) if len(np.unique(prediction)) > 1 else 0.0,
        "recall_pd": float(pd_value),
        "pf": float(pf_value),
        "gmean": float(np.sqrt(max(pd_value * (1.0 - pf_value), 0.0))),
        "d2h": float(np.sqrt((1.0 - pd_value) ** 2 + pf_value**2) / np.sqrt(2.0)),
    }


def profile_distance(source_x: pd.DataFrame, target_x: pd.DataFrame) -> float:
    columns = sorted(set(source_x.columns) & set(target_x.columns))
    source = np.nan_to_num(source_x[columns].to_numpy(dtype=float))
    target = np.nan_to_num(target_x[columns].to_numpy(dtype=float))
    mean_gap = np.mean(np.abs(np.mean(source, axis=0) - np.mean(target, axis=0)))
    std_gap = np.mean(np.abs(np.std(source, axis=0) - np.std(target, axis=0)))
    return float(mean_gap + 0.5 * std_gap)


def label_free_split(dataset, seed: int):
    identifiers = np.arange(len(dataset.x), dtype=int)
    rng = np.random.default_rng(int(seed))
    rng.shuffle(identifiers)
    cut = max(1, int(round(0.20 * len(identifiers))))
    train_ids = identifiers[:cut]
    test_ids = identifiers[cut:]
    return (
        dataset.x.iloc[train_ids].reset_index(drop=True),
        dataset.x.iloc[test_ids].reset_index(drop=True),
        pd.Series(np.zeros(len(train_ids), dtype=int)),
        test_ids,
    )


def select_sources(datasets, target, target_train: pd.DataFrame, top_k: int):
    candidates = [item for item in datasets if item.group == target.group and item.name != target.name]
    if not candidates:
        candidates = [item for item in datasets if item.name != target.name]
    scored = []
    for source in candidates:
        try:
            distance = profile_distance(source.x, target_train)
        except Exception:
            distance = float("inf")
        scored.append((distance, source))
    scored.sort(key=lambda item: item[0])
    selected = scored[: min(top_k, len(scored))]
    distances = np.asarray([item[0] for item in selected], dtype=float)
    finite = np.isfinite(distances)
    if not finite.any():
        distances = np.ones(len(selected), dtype=float)
        weights = np.full(len(selected), 1.0 / max(len(selected), 1))
    else:
        fill = float(np.nanmax(distances[finite]) + 1.0)
        distances = np.where(finite, distances, fill)
        inverse = 1.0 / np.maximum(distances, 1e-6)
        weights = inverse / inverse.sum()
    return [item[1] for item in selected], weights, distances


def run(args: argparse.Namespace) -> pd.DataFrame:
    datasets = CPDP.load_datasets(args.processed)
    targets = datasets[: args.max_targets] if args.max_targets else datasets
    rows = []
    total = len(targets) * len(args.seeds)
    completed = 0
    for target in targets:
        for seed in args.seeds:
            completed += 1
            print(f"[{completed}/{total}] seed={seed} {target.group}/{target.name}", flush=True)
            if args.split_policy == "label_free":
                train_x, test_x, hidden_train_y, test_ids = label_free_split(target, int(seed))
                deferred_labels = None
            else:
                train_x, test_x, hidden_train_y, test_y = CPDP.split_target(target, int(seed))
                deferred_labels = test_y.to_numpy(dtype=int)
            sources, source_weights, distances = select_sources(datasets, target, train_x, args.top_k)
            target_family = TENDENCY.target_tendency_family(train_x, test_x)
            anchor_score = 0.5 * target_family["positive_tail_q60_wlr"] + 0.5 * target_family["positive_tail_q65_wlr"]
            anchor_prediction = (anchor_score >= 0.5).astype(int)
            base = {
                "target_group": target.group,
                "target_dataset": target.name,
                "seed": int(seed),
                "source_count": len(sources),
                "selected_sources": ";".join(f"{item.group}/{item.name}" for item in sources),
                "mean_source_target_distance": float(np.mean(distances)) if len(distances) else np.nan,
                "target_labels_used_for_scores": False,
                "target_labels_used_for_split": args.split_policy == "stratified",
            }
            scores = {"PTT-Consensus": ("anchor", anchor_score)}
            for method in args.methods:
                transfer = CPDP.predict(method, sources, train_x, hidden_train_y, test_x)
                dart = dart_score(anchor_score, transfer, anchor_prediction)
                name = method.replace("_py_port", "")
                scores[name] = ("cpdp_transfer", transfer)
                scores[f"DART-CPDP-{name}"] = ("dart_block_rank", dart)
            labels = target.y.iloc[test_ids].to_numpy(dtype=int) if deferred_labels is None else deferred_labels
            for method, (fusion, score) in scores.items():
                rows.append({
                    **base,
                    "method": method,
                    "fusion": fusion,
                    **metric_row(labels, score),
                    "partition_changed": bool(
                        fusion == "dart_block_rank"
                        and not np.array_equal((score >= 0.5).astype(int), anchor_prediction)
                    ),
                })
    return pd.DataFrame(rows)


def paired_table(frame: pd.DataFrame) -> pd.DataFrame:
    anchor = frame[frame.method.eq("PTT-Consensus")].set_index(["target_group", "target_dataset", "seed"])
    rows = []
    for method in sorted(frame.loc[frame.method.str.startswith("DART-CPDP-"), "method"].unique()):
        dart = frame[frame.method.eq(method)].set_index(["target_group", "target_dataset", "seed"])
        transfer_name = method.replace("DART-CPDP-", "")
        transfer = frame[frame.method.eq(transfer_name)].set_index(["target_group", "target_dataset", "seed"])
        for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc", "gmean", "d2h"):
            d = dart[metric] - transfer[metric]
            rows.append({
                "method": method,
                "baseline": transfer_name,
                "metric": metric,
                "mean_delta_dart_vs_cpdp": float(d.mean()),
                "wins": int((d > 1e-12).sum()),
                "ties": int((d.abs() <= 1e-12).sum()),
                "losses": int((d < -1e-12).sum()),
            })
        d = dart["auc_pr"] - anchor["auc_pr"]
        rows.append({
            "method": method,
            "baseline": "PTT-Consensus",
            "metric": "auc_pr_vs_anchor",
            "mean_delta_dart_vs_cpdp": float(d.mean()),
            "wins": int((d > 1e-12).sum()),
            "ties": int((d.abs() <= 1e-12).sum()),
            "losses": int((d < -1e-12).sum()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=EXPERIMENT / "data_ccfa_scope")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "cpdp_dart_seed42")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-targets", type=int, default=0)
    parser.add_argument("--split-policy", choices=("label_free", "stratified"), default="label_free")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = run(args)
    frame.to_csv(args.output / "run_metrics.csv", index=False)
    ok = frame[frame.partition_changed.eq(False)].copy()
    summary = ok.groupby(["method", "fusion"], as_index=False)[
        ["balanced_accuracy", "accuracy", "auc", "auc_pr", "f1", "mcc", "recall_pd", "pf", "gmean", "d2h"]
    ].mean().sort_values(["balanced_accuracy", "auc_pr"], ascending=[False, False])
    target_means = ok.groupby(["target_group", "target_dataset", "method", "fusion"], as_index=False)[
        ["balanced_accuracy", "accuracy", "auc", "auc_pr", "f1", "mcc", "recall_pd", "pf", "gmean", "d2h"]
    ].mean()
    pairs = paired_table(ok)
    summary.to_csv(args.output / "summary.csv", index=False)
    target_means.to_csv(args.output / "target_means.csv", index=False)
    pairs.to_csv(args.output / "paired_comparisons.csv", index=False)
    manifest = {
        "protocol": "CPDP with an unlabeled target partition; target labels used only after scores are fixed" if args.split_policy == "label_free" else "CPDP with a label-stratified target partition; target labels excluded from score construction",
        "target_count": int(target_means[["target_group", "target_dataset"]].drop_duplicates().shape[0]),
        "seeds": [int(x) for x in args.seeds],
        "top_k": int(args.top_k),
        "dart_weight": WEIGHT,
        "anchor": "PTT-Consensus = 0.5 positive_tail_q60_wlr + 0.5 positive_tail_q65_wlr",
        "cpdp_methods": list(args.methods),
        "source_script_sha256": sha256_file(CPDP_RUNNER),
        "dart_script_sha256": sha256_file(Path(__file__)),
        "target_labels_used_for_scores": False,
        "target_labels_used_for_split": args.split_policy == "stratified",
        "all_dart_partitions_preserved": bool(ok.loc[ok.fusion.eq("dart_block_rank"), "partition_changed"].eq(False).all()),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="ascii")
    report = [
        "# DART-CPDP Comparison",
        "",
        "- Scope: all available 68 target datasets.",
        "- Protocol: same-family source selection using target-train features only; target labels are hidden until final scoring.",
        "- Anchor: PTT-Consensus target-only score.",
        "- Transfer branches: six existing CPDP Python ports.",
        "- DART: blockwise rank transfer with weight 0.75; hard anchor partition is invariant.",
        "",
        "## Summary",
        "",
        summary.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Paired comparisons",
        "",
        pairs.to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    (args.output / "DART_CPDP_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
