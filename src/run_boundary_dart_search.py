from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
PACE_ROOT = Path(r"C:\Users\11745\Desktop\PACE-HDP-Research-20260805")
PROJECT = Path(r"C:\Users\11745\Desktop\project7")
CARR = Path(r"C:\Users\11745\Desktop\CARR-HDP-Research-20260805")
EXPERIMENT = Path(
    r"C:\Users\11745\Documents\Codex\2026-07-28"
    r"\outputs-project7-resume-prompt-md\work\tac_tbts_experiment"
)
OUTPUT = ROOT / "results" / "boundary_dart_search"
SEED = 42
WEIGHT = 0.75

CANDIDATES = (
    ("fixed", 0.0, 1.00),
    ("boundary_sqrt", 0.5, 1.00),
    ("boundary_linear", 1.0, 1.00),
    ("boundary_square", 2.0, 1.00),
    ("trust_half", 0.0, 0.50),
    ("boundary_linear_trust_half", 1.0, 0.50),
    ("trust_quarter", 0.0, 0.25),
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CORE = load_module("pace_core", PACE_ROOT / "src" / "run_pace_stage1.py")
DART = load_module("dart_core", ROOT / "src" / "run_dart.py")


def development_keys(root):
    return set(
        (path.parent.name, path.stem)
        for path in (root / "normalized").rglob("*.csv")
    )


def boundary_dart_score(anchor_score, transfer_score, prediction, gamma, cap):
    anchor_score = np.asarray(anchor_score, dtype=float)
    transfer_score = np.asarray(transfer_score, dtype=float)
    prediction = np.asarray(prediction, dtype=int)
    score = np.empty(len(prediction), dtype=float)
    for block in (0, 1):
        mask = prediction == block
        if not np.any(mask):
            continue
        anchor_rank = CORE.rank01(anchor_score[mask])
        transfer_rank = CORE.rank01(transfer_score[mask])
        capped = anchor_rank + np.clip(
            transfer_rank - anchor_rank, -float(cap), float(cap)
        )
        uncertainty = anchor_rank if block == 0 else 1.0 - anchor_rank
        if float(gamma) == 0.0:
            local_weight = np.full(len(anchor_rank), WEIGHT, dtype=float)
        else:
            local_weight = WEIGHT * np.power(
                np.clip(uncertainty, 0.0, 1.0), float(gamma)
            )
        refined = (1.0 - local_weight) * anchor_rank + local_weight * capped
        refined_rank = CORE.rank01(refined)
        if block == 0:
            score[mask] = 0.499 * refined_rank
        else:
            score[mask] = 0.501 + 0.499 * refined_rank
    if not np.array_equal((score >= 0.5).astype(int), prediction):
        raise ValueError("Boundary DART changed anchor predictions")
    return score


def evaluate_frame(frame, candidate):
    name, gamma, cap = candidate
    labels = frame.label.to_numpy(int)
    prediction = frame.anchor_prediction.to_numpy(int)
    score = boundary_dart_score(
        frame.anchor_score.to_numpy(float),
        frame.dice_score.to_numpy(float),
        prediction,
        gamma,
        cap,
    )
    anchor = DART.metrics(labels, frame.anchor_score.to_numpy(float), prediction)
    candidate_metrics = DART.metrics(labels, score, prediction)
    row = {
        "target_group": frame.target_group.iloc[0],
        "target_dataset": frame.target_dataset.iloc[0],
        "split_seed": int(frame.split_seed.iloc[0]),
        "candidate": name,
        "gamma": float(gamma),
        "cap": float(cap),
    }
    for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc"):
        row["anchor_" + metric] = anchor[metric]
        row["candidate_" + metric] = candidate_metrics[metric]
        row["delta_" + metric] = candidate_metrics[metric] - anchor[metric]
    return row, score


def candidate_summary(rows, scope):
    frame = pd.DataFrame(rows)
    summaries = []
    families = []
    for candidate, part in frame.groupby("candidate", sort=False):
        family = part.groupby("target_group", as_index=False).agg(
            mean_delta_auc=("delta_auc", "mean"),
            mean_delta_auc_pr=("delta_auc_pr", "mean"),
        )
        for row in family.itertuples(index=False):
            families.append(
                {
                    "scope": scope,
                    "candidate": candidate,
                    "target_group": row.target_group,
                    "mean_delta_auc": row.mean_delta_auc,
                    "mean_delta_auc_pr": row.mean_delta_auc_pr,
                }
            )
        summaries.append(
            {
                "scope": scope,
                "candidate": candidate,
                "target_count": int(len(part)),
                "mean_delta_auc": float(part.delta_auc.mean()),
                "mean_delta_auc_pr": float(part.delta_auc_pr.mean()),
                "nonnegative_auc_targets": int((part.delta_auc >= -1e-12).sum()),
                "nonnegative_auc_pr_targets": int((part.delta_auc_pr >= -1e-12).sum()),
                "nonnegative_families_both": int(
                    ((family.mean_delta_auc >= -1e-12) & (family.mean_delta_auc_pr >= -1e-12)).sum()
                ),
            }
        )
    return pd.DataFrame(summaries), pd.DataFrame(families)


def select_candidate(summary):
    eligible = summary[
        (summary.mean_delta_auc >= -1e-12)
        & (summary.mean_delta_auc_pr >= -1e-12)
        & (summary.nonnegative_families_both >= 3)
    ].copy()
    if eligible.empty:
        return None
    eligible["combined_gain"] = eligible.mean_delta_auc + eligible.mean_delta_auc_pr
    order = {name: index for index, (name, _gamma, _cap) in enumerate(CANDIDATES)}
    eligible["registered_order"] = eligible.candidate.map(order)
    return str(
        eligible.sort_values(
            ["combined_gain", "registered_order"],
            ascending=[False, True],
            kind="stable",
        ).iloc[0].candidate
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    internal = CORE.load_modules(
        ROOT / "results" / "evidence" / "dice_seed42_all68" / "module_predictions.csv.gz",
        CORE.BRANCH,
        CORE.RUN_FEATURES,
        SEED,
    )
    by_key = {
        key: CORE.prepare_target(frame)
        for key, frame in internal.groupby(
            ["target_group", "target_dataset"], sort=True
        )
    }
    dev_keys = development_keys(PROJECT / "processed")
    confirmation_keys = set(by_key) - dev_keys
    if len(dev_keys) != 33 or len(confirmation_keys) != 35:
        raise ValueError("Development/confirmation scope mismatch")

    dev_rows = []
    for candidate in CANDIDATES:
        for key in sorted(dev_keys):
            row, _score = evaluate_frame(by_key[key], candidate)
            dev_rows.append(row)
    dev_summary, dev_family = candidate_summary(dev_rows, "development_33")
    selected = select_candidate(dev_summary)

    confirmation_rows = []
    if selected is not None:
        candidate = next(item for item in CANDIDATES if item[0] == selected)
        for key in sorted(confirmation_keys):
            row, _score = evaluate_frame(by_key[key], candidate)
            confirmation_rows.append(row)
    confirmation_summary, confirmation_family = candidate_summary(
        confirmation_rows, "confirmation_35"
    ) if confirmation_rows else (pd.DataFrame(), pd.DataFrame())

    external = pd.read_csv(
        CARR / "results" / "external_15x10" / "module_predictions.csv.gz"
    ).rename(columns={"row_id": "target_row_id", "label": "label"})
    external_rows = []
    if selected is not None:
        candidate = next(item for item in CANDIDATES if item[0] == selected)
        for _key, frame in external.groupby(
            ["target_group", "target_dataset", "split_seed"], sort=True
        ):
            row, _score = evaluate_frame(frame, candidate)
            external_rows.append(row)
    external_runs = pd.DataFrame(external_rows)
    if len(external_runs):
        external_targets = external_runs.groupby(
            ["target_group", "target_dataset", "candidate"], as_index=False
        )[
            [
                "delta_balanced_accuracy",
                "delta_auc",
                "delta_auc_pr",
                "delta_mcc",
            ]
        ].mean()
        external_summary, external_family = candidate_summary(
            external_targets.assign(
                split_seed=-1,
                anchor_balanced_accuracy=0.0,
                candidate_balanced_accuracy=0.0,
                anchor_auc=0.0,
                candidate_auc=0.0,
                anchor_auc_pr=0.0,
                candidate_auc_pr=0.0,
                anchor_mcc=0.0,
                candidate_mcc=0.0,
            ).to_dict("records"),
            "external_15x10",
        )
    else:
        external_targets = pd.DataFrame()
        external_summary = pd.DataFrame()
        external_family = pd.DataFrame()

    selected_is_new = selected is not None and selected != "fixed"
    confirmation_pass = False
    external_pass = False
    if selected_is_new and len(confirmation_summary):
        row = confirmation_summary.iloc[0]
        confirmation_pass = bool(
            row.mean_delta_auc >= 0.010
            and row.mean_delta_auc_pr >= 0.015
            and row.nonnegative_auc_pr_targets >= 26
        )
    if selected_is_new and len(external_summary):
        row = external_summary.iloc[0]
        external_pass = bool(
            row.mean_delta_auc >= 0.009
            and row.mean_delta_auc_pr >= 0.045
            and row.nonnegative_auc_pr_targets >= 14
        )
    decision = {
        "selected_candidate": selected,
        "selected_is_new": selected_is_new,
        "confirmation_gate_passed": confirmation_pass,
        "external_gate_passed": external_pass,
        "continue_to_full68_10seed": bool(
            selected_is_new and confirmation_pass and external_pass
        ),
        "target_labels_used_by_score": False,
        "hard_prediction_invariance_by_construction": True,
    }

    pd.DataFrame(dev_rows).to_csv(args.output / "development_candidate_targets.csv", index=False)
    dev_summary.to_csv(args.output / "development_candidate_summary.csv", index=False)
    dev_family.to_csv(args.output / "development_candidate_families.csv", index=False)
    pd.DataFrame(confirmation_rows).to_csv(args.output / "confirmation_targets.csv", index=False)
    confirmation_summary.to_csv(args.output / "confirmation_summary.csv", index=False)
    confirmation_family.to_csv(args.output / "confirmation_families.csv", index=False)
    external_runs.to_csv(args.output / "external_runs.csv", index=False)
    external_targets.to_csv(args.output / "external_targets.csv", index=False)
    external_summary.to_csv(args.output / "external_summary.csv", index=False)
    external_family.to_csv(args.output / "external_families.csv", index=False)
    (args.output / "decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    print(dev_summary.to_string(index=False))
    print(confirmation_summary.to_string(index=False))
    print(external_summary.to_string(index=False))
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
