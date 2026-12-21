from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "results" / "dart_full68_10seed" / "module_predictions.csv.gz"
DEV = ROOT / "results" / "dart_seed42_and_external" / "development_weight_targets.csv"
OUTPUT = ROOT / "results" / "ccfa_completion" / "sensitivity"
WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)


def load_dart():
    path = ROOT / "src" / "run_dart.py"
    spec = importlib.util.spec_from_file_location("dart_core", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def product_line(group, dataset):
    dataset = str(dataset)
    if group == "PROMISE":
        return "PROMISE/" + ("xerces" if dataset == "xerces-init" else dataset.split("-", 1)[0])
    return str(group) + "/" + dataset


def metrics(core, frame, weight):
    labels = frame.label.to_numpy(int)
    anchor = frame.anchor_score.to_numpy(float)
    transfer = frame.dice_score.to_numpy(float)
    prediction = frame.anchor_prediction.to_numpy(int)
    score = core.dart_score(anchor, transfer, prediction, weight)
    return {
        "auc": core.metrics(labels, score, prediction)["auc"],
        "auc_pr": core.metrics(labels, score, prediction)["auc_pr"],
        "bacc": core.metrics(labels, score, prediction)["balanced_accuracy"],
        "mcc": core.metrics(labels, score, prediction)["mcc"],
    }


def evaluate_all(core, data, weight):
    rows = []
    for key, frame in data.groupby(["target_group", "target_dataset", "split_seed"], sort=True):
        result = metrics(core, frame, weight)
        anchor = metrics(core, frame, 0.0)
        rows.append({
            "target_group": key[0], "target_dataset": key[1], "split_seed": int(key[2]),
            "product_line": product_line(key[0], key[1]), "weight": weight,
            **{f"{name}": value for name, value in result.items()},
            **{f"delta_{name}": result[name] - anchor[name] for name in result},
        })
    return pd.DataFrame(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    core = load_dart()
    data = pd.read_csv(INPUT)
    all_rows = pd.concat([evaluate_all(core, data, weight) for weight in WEIGHTS], ignore_index=True)
    summary = all_rows.groupby("weight", as_index=False)[["auc", "auc_pr", "bacc", "mcc", "delta_auc", "delta_auc_pr"]].mean()
    family = all_rows.groupby(["weight", "product_line"], as_index=False)[["delta_auc", "delta_auc_pr"]].mean()
    failures = all_rows[all_rows.weight == 0.75].sort_values(["delta_auc_pr", "delta_auc"]).head(20)
    gains = all_rows[all_rows.weight == 0.75].sort_values(["delta_auc_pr", "delta_auc"], ascending=False).head(20)

    dev = pd.read_csv(DEV)
    dev["product_line"] = [product_line(g, d) for g, d in zip(dev.target_group, dev.target_dataset)]
    lopo_rows = []
    for held_out in sorted(dev.product_line.unique()):
        # The frozen development file contains one row per candidate weight.
        candidates = []
        for weight, frame in dev.groupby("weight"):
            train = frame[frame.product_line != held_out]
            family_stats = train.groupby("target_group")[["delta_auc", "delta_auc_pr"]].mean()
            if train.delta_auc.mean() >= -1e-12 and train.delta_auc_pr.mean() >= -1e-12 and (family_stats.delta_auc >= -1e-12).sum() >= 3 and (family_stats.delta_auc_pr >= -1e-12).sum() >= 3:
                candidates.append((float(weight), float(train.delta_auc.mean() + train.delta_auc_pr.mean())))
        selected = max(candidates, key=lambda item: (item[1], -item[0]))[0] if candidates else None
        held = dev[dev.product_line == held_out]
        lopo_rows.append({"held_out_product_line": held_out, "selected_weight": selected, "held_out_mean_delta_auc": float(held[held.weight == selected].delta_auc.mean()) if selected is not None else None, "held_out_mean_delta_auc_pr": float(held[held.weight == selected].delta_auc_pr.mean()) if selected is not None else None})
    lopo = pd.DataFrame(lopo_rows)

    summary.to_csv(OUTPUT / "weight_summary.csv", index=False)
    family.to_csv(OUTPUT / "weight_product_line_means.csv", index=False)
    failures.to_csv(OUTPUT / "dart_w075_failure_cases.csv", index=False)
    gains.to_csv(OUTPUT / "dart_w075_gain_cases.csv", index=False)
    lopo.to_csv(OUTPUT / "lopo_product_line_weight_selection.csv", index=False)
    (OUTPUT / "manifest.json").write_text(json.dumps({"input_sha256": sha256(INPUT), "weights": WEIGHTS, "target_count": 68, "seed_count": int(data.split_seed.nunique())}, indent=2) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
