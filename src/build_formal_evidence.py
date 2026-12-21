from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


ROOT = Path(__file__).resolve().parent.parent
PROJECT = Path(r"C:\Users\11745\Desktop\project7")
CARR_ROOT = Path(r"C:\Users\11745\Desktop\CARR-HDP-Research-20260805")

DART_RESULTS = ROOT / "results" / "dart_full68_10seed"
DART_EXTERNAL = ROOT / "results" / "dart_seed42_and_external"
FORMAL_SUMMARY = (
    PROJECT
    / "paper_ccfa_full_rewrite_20260804"
    / "data"
    / "final_68_method_summary.csv"
)
CARR_RESULTS = CARR_ROOT / "results" / "external_15x10"
OUTPUT = ROOT / "reports" / "formal_evidence"

PRIMARY_PROTOCOL = "P1: unlabeled target, 10 seeds"
METRICS = ("balanced_accuracy", "auc", "auc_pr", "f1", "mcc", "gmean", "d2h")
LOWER_IS_BETTER = {"d2h"}
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260805


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    sampled = rng.choice(
        values,
        size=(BOOTSTRAP_REPLICATES, len(values)),
        replace=True,
    ).mean(axis=1)
    lower, upper = np.quantile(sampled, [0.025, 0.975])
    return float(lower), float(upper)


def paired_rank_biserial(delta: np.ndarray) -> float:
    delta = np.asarray(delta, dtype=float)
    nonzero = delta[np.abs(delta) > 1e-15]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    denominator = positive + negative
    return (positive - negative) / denominator if denominator else 0.0


def add_metric_ranks(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = frame.copy()
    for metric in METRICS:
        ascending = metric in LOWER_IS_BETTER
        ranked["rank_" + metric] = ranked[metric].rank(
            method="min", ascending=ascending
        ).astype(int)
    rank_columns = ["rank_" + metric for metric in METRICS]
    ranked["mean_metric_rank"] = ranked[rank_columns].mean(axis=1)
    return ranked.sort_values(
        ["mean_metric_rank", "rank_auc", "rank_auc_pr", "display_name"],
        kind="stable",
    ).reset_index(drop=True)


def build_dart_row(summary: pd.DataFrame, target_means: pd.DataFrame) -> dict:
    anchor = summary.loc[summary.method == "full_ood_gated_ptt"]
    if len(anchor) != 1:
        raise ValueError("Expected exactly one formal OPT-HDP anchor row")
    anchor = anchor.iloc[0]
    mean_delta_auc = float(target_means.delta_auc.mean())
    mean_delta_auc_pr = float(target_means.delta_auc_pr.mean())
    return {
        "method": "dart_hdp",
        "balanced_accuracy": float(target_means.dart_balanced_accuracy.mean()),
        "auc": float(target_means.dart_auc.mean()),
        "auc_pr": float(target_means.dart_auc_pr.mean()),
        "f1": float(anchor.f1),
        "mcc": float(target_means.dart_mcc.mean()),
        "gmean": float(anchor.gmean),
        "d2h": float(anchor.d2h),
        "protocol": PRIMARY_PROTOCOL,
        "runs": 680,
        "display_name": "DART-HDP",
        "anchor_method": "OPT-HDP",
        "mean_delta_auc_vs_anchor": mean_delta_auc,
        "mean_delta_auc_pr_vs_anchor": mean_delta_auc_pr,
    }


def compare_external() -> tuple[pd.DataFrame, pd.DataFrame]:
    dart_delta = pd.read_csv(DART_EXTERNAL / "external_15_target_means.csv")
    carr_means = pd.read_csv(CARR_RESULTS / "target_means.csv")
    pivot = carr_means.pivot(
        index=["target_group", "target_dataset"],
        columns="method",
        values=["balanced_accuracy", "auc", "auc_pr", "mcc"],
    )
    pivot.columns = ["{}_{}".format(metric, method) for metric, method in pivot.columns]
    pivot = pivot.reset_index()
    merged = dart_delta.merge(
        pivot,
        on=["target_group", "target_dataset"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != 15:
        raise ValueError("Expected 15 external targets shared by DART and CARR")

    for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc"):
        hard = merged[metric + "_historical_hard_gate"]
        merged["dart_" + metric] = hard + merged["delta_" + metric]
        merged["dart_minus_carr_" + metric] = (
            merged["dart_" + metric] - merged[metric + "_carr_hdp"]
        )

    rows = []
    for metric in ("balanced_accuracy", "auc", "auc_pr", "mcc"):
        delta = merged["dart_minus_carr_" + metric].to_numpy(float)
        lower, upper = bootstrap_ci(delta)
        if np.all(np.abs(delta) <= 1e-15):
            statistic = 0.0
            p_two_sided = 1.0
        else:
            test = wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
            statistic = float(test.statistic)
            p_two_sided = float(test.pvalue)
        rows.append(
            {
                "metric": metric,
                "mean_dart": float(merged["dart_" + metric].mean()),
                "mean_carr": float(merged[metric + "_carr_hdp"].mean()),
                "mean_delta_dart_minus_carr": float(delta.mean()),
                "median_delta_dart_minus_carr": float(np.median(delta)),
                "wins": int((delta > 1e-12).sum()),
                "ties": int((np.abs(delta) <= 1e-12).sum()),
                "losses": int((delta < -1e-12).sum()),
                "bootstrap_ci_lower": lower,
                "bootstrap_ci_upper": upper,
                "wilcoxon_statistic": statistic,
                "wilcoxon_p_two_sided": p_two_sided,
                "paired_rank_biserial": paired_rank_biserial(delta),
            }
        )
    return merged, pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    view = frame[columns].copy()
    for column in columns:
        if pd.api.types.is_float_dtype(view[column]):
            view[column] = view[column].map(lambda value: f"{value:.{digits}f}")
    headers = "| " + " | ".join(columns) + " |"
    rule = "|" + "|".join(["---"] * len(columns)) + "|"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in view.itertuples(index=False, name=None)
    ]
    return "\n".join([headers, rule] + rows)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(FORMAL_SUMMARY)
    target_means = pd.read_csv(DART_RESULTS / "target_means.csv")
    if len(target_means) != 68:
        raise ValueError("Expected 68 DART target means")

    dart_row = build_dart_row(summary, target_means)
    all_methods = pd.concat([summary, pd.DataFrame([dart_row])], ignore_index=True)
    primary = all_methods[all_methods.protocol == PRIMARY_PROTOCOL].copy()
    if len(primary) != 20:
        raise ValueError("Expected DART plus 19 strict P1 methods")

    primary_ranked = add_metric_ranks(primary)
    all_ranked = add_metric_ranks(all_methods)
    external_targets, external_statistics = compare_external()

    primary_ranked.to_csv(OUTPUT / "strict_p1_method_ranking.csv", index=False)
    all_ranked.to_csv(OUTPUT / "all_protocol_descriptive_ranking.csv", index=False)
    external_targets.to_csv(OUTPUT / "dart_vs_carr_external_targets.csv", index=False)
    external_statistics.to_csv(OUTPUT / "dart_vs_carr_external_statistics.csv", index=False)

    dart_primary = primary_ranked.loc[primary_ranked.display_name == "DART-HDP"].iloc[0]
    dart_all = all_ranked.loc[all_ranked.display_name == "DART-HDP"].iloc[0]
    report = [
        "# DART-HDP Formal Comparative Evidence",
        "",
        "## Strict same-protocol ranking",
        "",
        "This ranking contains DART-HDP and the 19 methods evaluated under P1 "
        "(68 targets, ten seeds, unlabeled target at prediction time).",
        "",
        markdown_table(
            primary_ranked,
            [
                "display_name",
                "balanced_accuracy",
                "auc",
                "auc_pr",
                "mcc",
                "rank_balanced_accuracy",
                "rank_auc",
                "rank_auc_pr",
                "rank_mcc",
            ],
        ),
        "",
        "DART strict-P1 ranks: BAcc {}, AUC {}, AUC-PR {}, MCC {}.".format(
            int(dart_primary.rank_balanced_accuracy),
            int(dart_primary.rank_auc),
            int(dart_primary.rank_auc_pr),
            int(dart_primary.rank_mcc),
        ),
        "",
        "## Cross-protocol descriptive position",
        "",
        "The all-method table is descriptive only because P1, P2, and P3 differ in "
        "seed count and target-label access.",
        "",
        "DART all-protocol ranks: BAcc {}, AUC {}, AUC-PR {}, MCC {}.".format(
            int(dart_all.rank_balanced_accuracy),
            int(dart_all.rank_auc),
            int(dart_all.rank_auc_pr),
            int(dart_all.rank_mcc),
        ),
        "",
        "## External DART-HDP versus CARR-HDP",
        "",
        markdown_table(
            external_statistics,
            [
                "metric",
                "mean_dart",
                "mean_carr",
                "mean_delta_dart_minus_carr",
                "wins",
                "ties",
                "losses",
                "bootstrap_ci_lower",
                "bootstrap_ci_upper",
                "wilcoxon_p_two_sided",
                "paired_rank_biserial",
            ],
        ),
        "",
        "## Provenance",
        "",
        "- formal_summary_sha256: `{}`".format(sha256_file(FORMAL_SUMMARY)),
        "- dart_target_means_sha256: `{}`".format(
            sha256_file(DART_RESULTS / "target_means.csv")
        ),
        "- carr_target_means_sha256: `{}`".format(
            sha256_file(CARR_RESULTS / "target_means.csv")
        ),
        "- dart_external_delta_sha256: `{}`".format(
            sha256_file(DART_EXTERNAL / "external_15_target_means.csv")
        ),
    ]
    (OUTPUT / "FORMAL_COMPARATIVE_EVIDENCE.md").write_text(
        "\n".join(report) + "\n", encoding="ascii"
    )

    manifest = {
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "strict_p1_method_count": int(len(primary_ranked)),
        "all_protocol_method_count": int(len(all_ranked)),
        "external_target_count": int(len(external_targets)),
        "dart_strict_p1_ranks": {
            metric: int(dart_primary["rank_" + metric]) for metric in METRICS
        },
        "dart_all_protocol_ranks": {
            metric: int(dart_all["rank_" + metric]) for metric in METRICS
        },
        "input_sha256": {
            "formal_summary": sha256_file(FORMAL_SUMMARY),
            "dart_target_means": sha256_file(DART_RESULTS / "target_means.csv"),
            "carr_target_means": sha256_file(CARR_RESULTS / "target_means.csv"),
            "dart_external_delta": sha256_file(
                DART_EXTERNAL / "external_15_target_means.csv"
            ),
        },
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    main()
