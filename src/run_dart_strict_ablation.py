from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = Path(
    r"C:\Users\11745\Documents\Codex\2026-07-28"
    r"\outputs-project7-resume-prompt-md\work\tac_tbts_experiment"
)
STRICT_PATH = EXPERIMENT / "run_strict_inductive_protocol_robustness.py"
DICE_PATH = ROOT / "src" / "build_dice_evidence.py"
DART_PATH = ROOT / "src" / "run_dart.py"
MIST_PATH = Path(r"C:\Users\11745\Desktop\MIST-HDP-Research-20260805") / "src" / "run_mist_deepsets.py"

PROCESSED = EXPERIMENT / "data_ccfa_scope"
SOURCE_ARCHIVE = EXPERIMENT / "data_expanded"
OUTPUT = ROOT / "results" / "strict_label_free" / "seed42"
SEED = 42
WEIGHT = 0.75
ACTIVE_TARGET_PATH = None
ACTIVE_TARGET_UNLOCKED = False


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STRICT = load_module("strict_protocol", STRICT_PATH)
DICE = load_module("dice_builder", DICE_PATH)
DART = load_module("dart_core", DART_PATH)
MIST = load_module("mist_deepsets", MIST_PATH)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_free_split(size, seed):
    identifiers = np.arange(size, dtype=int)
    adaptation, evaluation = train_test_split(
        identifiers,
        test_size=0.3,
        random_state=int(seed),
        shuffle=True,
    )
    return np.asarray(adaptation, dtype=int), np.asarray(evaluation, dtype=int)


def transform_token_array(frame, references, context):
    numeric = frame.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if numeric.shape[1] != len(references):
        raise ValueError("Metric count differs from fitted token reference")
    quantiles = []
    for column_index, column in enumerate(numeric.columns):
        values = numeric[column].to_numpy(dtype=float)
        reference = references[column_index]
        quantiles.append(
            np.searchsorted(reference, values, side="right")
            / max(len(reference), 1)
        )
    q = np.column_stack(quantiles)
    repeated_context = np.broadcast_to(
        np.asarray(context, dtype=np.float32)[None, :, :],
        (len(numeric), numeric.shape[1], np.asarray(context).shape[1]),
    )
    return np.concatenate(
        [
            q[:, :, None],
            (q ** 2)[:, :, None],
            np.abs(q - 0.5)[:, :, None],
            repeated_context,
        ],
        axis=2,
    ).astype(np.float32, copy=False)


def load_token_datasets(root):
    datasets = []
    paths = sorted((root / "normalized").rglob("*.csv"))
    for index, path in enumerate(paths, start=1):
        features = pd.read_csv(path, usecols=lambda column: column != "label")
        references, context = DICE.fit_token_reference(features)
        datasets.append(
            {
                "group": path.parent.name,
                "name": path.stem,
                "path": path,
                "x": features,
                "tokens": transform_token_array(features, references, context),
            }
        )
        if index % 10 == 0 or index == len(paths):
            print(
                "tokenized {}/{} datasets".format(index, len(paths)),
                flush=True,
            )
    return datasets


def load_feature_datasets(root):
    datasets = []
    for path in sorted((root / "normalized").rglob("*.csv")):
        datasets.append(
            SimpleNamespace(
                group=path.parent.name,
                name=path.stem,
                path=path,
                x=pd.read_csv(path, usecols=lambda column: column != "label"),
                y=None,
            )
        )
    return datasets


def read_labels(path):
    resolved = Path(path).resolve()
    if ACTIVE_TARGET_PATH == resolved and not ACTIVE_TARGET_UNLOCKED:
        raise RuntimeError("Attempted to read active target labels before score lock")
    return pd.read_csv(path, usecols=["label"]).label.astype(int).to_numpy()


def pad_token_array(tokens, width):
    data = np.zeros(
        (tokens.shape[0], width, tokens.shape[2]), dtype=np.float32
    )
    mask = np.zeros((tokens.shape[0], width), dtype=np.float32)
    count = min(tokens.shape[1], width)
    data[:, :count, :] = tokens[:, :count, :]
    mask[:, :count] = 1.0
    return data, mask


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(requested)


def seed_torch(seed):
    MIST.seed_everything(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model_device(tokens, mask, labels, weights, seed, device):
    seed_torch(seed)
    model = MIST.DeepSetClassifier().to(device)
    dataset = TensorDataset(
        torch.from_numpy(tokens),
        torch.from_numpy(mask),
        torch.from_numpy(labels.astype(np.float32)),
        torch.from_numpy(weights.astype(np.float32)),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=MIST.BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=MIST.LEARNING_RATE,
        weight_decay=MIST.WEIGHT_DECAY,
    )
    loss_function = nn.BCEWithLogitsLoss(reduction="none")
    model.train()
    for epoch in range(MIST.EPOCHS):
        running = 0.0
        weight_total = 0.0
        for batch_tokens, batch_mask, batch_labels, batch_weights in loader:
            batch_tokens = batch_tokens.to(device)
            batch_mask = batch_mask.to(device)
            batch_labels = batch_labels.to(device)
            batch_weights = batch_weights.to(device)
            optimizer.zero_grad()
            logits = model(batch_tokens, batch_mask, apply_token_dropout=True)
            losses = loss_function(logits, batch_labels)
            loss = (losses * batch_weights).sum() / batch_weights.sum().clamp(min=1e-8)
            loss.backward()
            optimizer.step()
            running += float((losses.detach() * batch_weights).sum().cpu())
            weight_total += float(batch_weights.sum().cpu())
        if epoch in (0, MIST.EPOCHS - 1):
            print(
                "epoch={} weighted_bce={:.6f} device={}".format(
                    epoch + 1, running / weight_total, device
                ),
                flush=True,
            )
    return model


def predict_model_device(model, tokens, mask, seed, device):
    seed_torch(seed)
    token_tensor = torch.from_numpy(tokens).to(device)
    mask_tensor = torch.from_numpy(mask).to(device)
    predictions = []
    model.eval()
    with torch.no_grad():
        predictions.append(
            torch.sigmoid(model(token_tensor, mask_tensor)).cpu().numpy()
        )
        for _ in range(MIST.MC_DROPOUT_VIEWS):
            predictions.append(
                torch.sigmoid(
                    model(token_tensor, mask_tensor, apply_token_dropout=True)
                )
                .cpu()
                .numpy()
            )
    return np.mean(np.column_stack(predictions), axis=1)


def train_group_model(datasets, target_group, seed, device):
    maximum_width = max(int(item["x"].shape[1]) for item in datasets)
    source_token_parts = []
    source_mask_parts = []
    source_labels = []
    source_projects = []
    for source in datasets:
        if source["group"] == target_group:
            continue
        labels = read_labels(source["path"])
        padded, mask = pad_token_array(source["tokens"], maximum_width)
        source_token_parts.append(padded)
        source_mask_parts.append(mask)
        source_labels.extend(labels.tolist())
        source_projects.extend(
            [source["group"] + "/" + source["name"]] * len(labels)
        )
    print("assembling strict set view for {}".format(target_group), flush=True)
    tokens = np.concatenate(source_token_parts, axis=0)
    mask = np.concatenate(source_mask_parts, axis=0)
    labels = np.asarray(source_labels, dtype=np.int64)
    projects = np.asarray(source_projects, dtype=str)
    weights = DICE.project_class_weights(projects, labels)
    print("training strict set view for {}".format(target_group), flush=True)
    model = train_model_device(tokens, mask, labels, weights, seed, device)
    return model, maximum_width


def source_setup_label_safe(datasets, selection, target_key):
    by_key = {(item.group, item.name): item for item in datasets}
    chosen = selection.sort_values("conservative_rank").head(3).copy()
    keys = list(zip(chosen.source_group, chosen.source_dataset))
    if target_key in keys:
        raise ValueError("Target project was selected as its own source")
    source_records = [by_key[key] for key in keys]
    weights = chosen.ensemble_weight.to_numpy(dtype=float)
    weights /= max(float(weights.sum()), STRICT.EPS)
    labels = [read_labels(source.path) for source in source_records]
    sources = [
        SimpleNamespace(
            group=source.group,
            name=source.name,
            path=source.path,
            x=source.x,
            y=pd.Series(label),
        )
        for source, label in zip(source_records, labels)
    ]
    return sources, weights, labels


def source_rows_to_text(selection):
    ordered = selection.sort_values("conservative_rank")
    return ";".join(
        "{}/{}".format(row.source_group, row.source_dataset)
        for row in ordered.itertuples(index=False)
    )


def main():
    global ACTIVE_TARGET_PATH, ACTIVE_TARGET_UNLOCKED
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--ablation",
        choices=["full", "no-set", "no-relation", "no-ood", "ptt-anchor"],
        default="full",
        help="Locked component ablation; labels remain guarded until score lock.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    print("strict device={}".format(device), flush=True)

    print("loading strict anchor datasets", flush=True)
    anchor_datasets = load_feature_datasets(PROCESSED)
    if len(anchor_datasets) != 68:
        raise ValueError("Expected 68 strict anchor datasets")
    anchor_by_key = {(item.group, item.name): item for item in anchor_datasets}

    print("loaded strict anchor datasets", flush=True)
    print("loading vectorized DICE datasets", flush=True)
    dice_datasets = load_token_datasets(PROCESSED)
    if len(dice_datasets) != 68:
        raise ValueError("Expected 68 DICE datasets")
    dice_by_key = {(item["group"], item["name"]): item for item in dice_datasets}
    print("loading source archive", flush=True)
    source_archive = load_feature_datasets(SOURCE_ARCHIVE)
    if len(source_archive) != 75:
        raise ValueError("Expected 75 source-archive projects")
    source_by_key = {
        (item.group, item.name): item for item in source_archive
    }

    run_rows = []
    module_rows = []
    selection_rows = []
    target_keys = sorted(anchor_by_key)
    current_group = None
    group_model = None
    maximum_width = None
    for target_index, key in enumerate(target_keys, start=1):
        if key[0] != current_group:
            current_group = key[0]
            if args.ablation != "no-set":
                group_model, maximum_width = train_group_model(
                    dice_datasets, current_group, args.seed, device
                )
        anchor_target = anchor_by_key[key]
        dice_target = dice_by_key[key]
        ACTIVE_TARGET_PATH = Path(dice_target["path"]).resolve()
        ACTIVE_TARGET_UNLOCKED = False
        adaptation, evaluation = label_free_split(len(dice_target["x"]), args.seed)
        train_x = dice_target["x"].iloc[adaptation]
        test_x = dice_target["x"].iloc[evaluation]

        selection_target = SimpleNamespace(
            group=key[0],
            name=key[1],
            x=train_x,
        )
        selection = STRICT.train_only_selection(
            anchor_datasets,
            selection_target,
            train_x,
            3,
        )
        selection["split_seed"] = int(args.seed)
        selection["target_partition_uses_labels"] = False
        selection_rows.append(selection)
        diagnostics = STRICT.target_selection_diagnostics(selection, selection_target)
        alpha = STRICT.tg_alpha(diagnostics)

        sources, source_weights, source_labels = source_setup_label_safe(
            anchor_datasets, selection, key
        )
        train_values = train_x.to_numpy(dtype=float)
        test_values = test_x[train_x.columns].to_numpy(dtype=float)
        source_arrays = [
            STRICT.align_source_to_target(source.x, train_x).to_numpy(dtype=float)
            for source in sources
        ]
        p_transfer = STRICT.compute_tbts(
            sources,
            source_arrays,
            source_labels,
            source_weights,
            train_x,
            test_x,
            train_values,
            test_values,
            STRICT.tendency_factors(source_arrays, source_labels, train_values),
        )
        tails = STRICT.target_tendency_family(train_x, test_x)
        p_ptt = np.clip(
            0.5 * tails["positive_tail_q60_wlr"]
            + 0.5 * tails["positive_tail_q65_wlr"],
            STRICT.EPS,
            1.0 - STRICT.EPS,
        )
        if args.ablation == "ptt-anchor":
            lambda_transfer = 0.0
        elif args.ablation == "no-ood":
            lambda_transfer = 1.0 - alpha
        else:
            lambda_transfer = 1.0 - alpha if diagnostics["ood_penalty"] <= 0.05 else 0.0
        anchor_score = (
            (1.0 - lambda_transfer) * p_ptt + lambda_transfer * p_transfer
        )
        anchor_prediction = (anchor_score >= 0.5).astype(int)

        if args.ablation == "no-set":
            p_set = np.zeros(len(test_x), dtype=float)
        else:
            target_references, target_context = DICE.fit_token_reference(train_x)
            target_array = transform_token_array(
                test_x, target_references, target_context
            )
            target_tokens, target_mask = pad_token_array(
                target_array, maximum_width
            )
            p_set = predict_model_device(
                group_model, target_tokens, target_mask, args.seed, device
            )

        if args.ablation == "no-relation":
            p_relation = np.zeros(len(test_x), dtype=float)
        else:
            relation_hypotheses = []
            relation_weights = []
            for source_row in selection.sort_values("conservative_rank").itertuples(index=False):
                source = source_by_key[(source_row.source_group, source_row.source_dataset)]
                if (source.group, source.name) == key:
                    raise ValueError("Target project entered the relation source set")
                relation_labels = read_labels(source.path)
                for structure_weight in DICE.STRUCTURE_WEIGHTS:
                    probability, _objective, _threshold, _scale = (
                        DICE.fit_predict_source_calibrated(
                            source.x,
                            relation_labels,
                            train_x,
                            test_x,
                            structure_weight,
                            args.seed,
                        )
                    )
                    relation_hypotheses.append(probability)
                    relation_weights.append(
                        float(source_row.ensemble_weight)
                        / len(DICE.STRUCTURE_WEIGHTS)
                    )
            _mean, p_relation, _uncertainty = DICE.robust_hypothesis_aggregate(
                np.column_stack(relation_hypotheses),
                np.asarray(relation_weights, dtype=float),
            )
        set_margin, _set_threshold, _set_scale = DICE.robust_margin(p_set)
        relation_margin, _relation_threshold, _relation_scale = DICE.robust_margin(
            p_relation
        )
        if args.ablation == "no-set":
            dice_score = relation_margin
        elif args.ablation == "no-relation":
            dice_score = set_margin
        else:
            dice_score = 0.5 * set_margin + 0.5 * relation_margin
        dart_score = DART.dart_score(
            anchor_score,
            dice_score,
            anchor_prediction,
            WEIGHT,
        )

        # This target's labels are read only after every score is fixed.
        ACTIVE_TARGET_UNLOCKED = True
        labels = read_labels(dice_target["path"])[evaluation].astype(int)
        anchor_metrics = DART.metrics(labels, anchor_score, anchor_prediction)
        dart_metrics = DART.metrics(labels, dart_score, anchor_prediction)
        row = {
            "target_group": key[0],
            "target_dataset": key[1],
            "split_seed": int(args.seed),
            "weight": WEIGHT,
            "target_partition_uses_labels": False,
            "source_selection_uses_target_labels": False,
            "selected_sources": source_rows_to_text(selection),
        }
        for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc"):
            row["anchor_" + metric] = anchor_metrics[metric]
            row["dart_" + metric] = dart_metrics[metric]
            row["delta_" + metric] = dart_metrics[metric] - anchor_metrics[metric]
        run_rows.append(row)

        for position, row_id in enumerate(evaluation):
            module_rows.append(
                {
                    "target_group": key[0],
                    "target_dataset": key[1],
                    "split_seed": int(args.seed),
                    "target_row_id": int(row_id),
                    "row_position": int(position),
                    "p_ptt": float(p_ptt[position]),
                    "p_transfer": float(p_transfer[position]),
                    "p_set": float(p_set[position]),
                    "p_relation": float(p_relation[position]),
                    "anchor_score": float(anchor_score[position]),
                    "dice_score": float(dice_score[position]),
                    "dart_score": float(dart_score[position]),
                    "anchor_prediction": int(anchor_prediction[position]),
                    "dart_prediction": int(dart_score[position] >= 0.5),
                    "label": int(labels[position]),
                    "labels_joined_after_all_scores": True,
                }
            )
        print(
            "[{}/{}] strict completed {}/{}".format(
                target_index, len(target_keys), key[0], key[1]
            ),
            flush=True,
        )

    runs = pd.DataFrame(run_rows)
    modules = pd.DataFrame(module_rows)
    selections = pd.concat(selection_rows, ignore_index=True)
    if len(runs) != 68:
        raise ValueError("Expected 68 strict target rows")
    if modules.groupby(["target_group", "target_dataset"]).target_row_id.nunique().shape[0] != 68:
        raise ValueError("Strict module evidence is incomplete")
    if not np.array_equal(
        modules.anchor_prediction.to_numpy(int),
        modules.dart_prediction.to_numpy(int),
    ):
        raise ValueError("Strict DART changed anchor predictions")

    decision = {
        "seed": int(args.seed),
        "target_count": int(len(runs)),
        "mean_delta_auc": float(runs.delta_auc.mean()),
        "mean_delta_auc_pr": float(runs.delta_auc_pr.mean()),
        "hard_metric_max_error": float(
            max(runs.delta_balanced_accuracy.abs().max(), runs.delta_mcc.abs().max())
        ),
        "prediction_vectors_equal": True,
        "criterion_1_auc_positive": bool(runs.delta_auc.mean() > 0.0),
        "criterion_2_auc_pr_positive": bool(runs.delta_auc_pr.mean() > 0.0),
        "criterion_3_prediction_invariance": True,
        "criterion_4_complete_coverage": bool(
            len(runs) == 68
            and modules.groupby(
                ["target_group", "target_dataset", "split_seed"]
            ).target_row_id.apply(lambda values: values.nunique() == len(values)).all()
        ),
        "target_partition_uses_labels": False,
        "source_selection_uses_target_labels": False,
        "runtime_target_label_guard": True,
        "selected_weight": WEIGHT,
        "device": str(device),
    }
    decision["strict_pilot_gate_passed"] = bool(
        all(value for key, value in decision.items() if key.startswith("criterion_"))
    )
    runs.to_csv(args.output / "run_metrics.csv", index=False)
    modules.to_csv(args.output / "module_predictions.csv.gz", index=False)
    selections.to_csv(args.output / "selected_sources.csv", index=False)
    (args.output / "decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    manifest = {
        "seed": int(args.seed),
        "ablation": args.ablation,
        "weight": WEIGHT,
        "target_count": int(len(runs)),
        "module_count": int(len(modules)),
        "target_partition_uses_labels": False,
        "source_selection_uses_target_labels": False,
        "runtime_target_label_guard": True,
        "processed_sha256_sample": sha256_file(
            sorted((PROCESSED / "normalized").rglob("*.csv"))[0]
        ),
        "script_sha256": sha256_file(Path(__file__)),
        "device": str(device),
        "torch_version": torch.__version__,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
