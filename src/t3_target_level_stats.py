#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T3 target-level 配对统计（第37轮规格 v1.0，主持人修正统计单位 35主检验/68exploratory）
指标：F13 各τ差异率 / F15 Brier差 / F17 翻转分解 / 无约束迁移-anchor直接差异率
方法：配对重采样 target 差值 B=10000，seed 20260901，主 CI = target 差值均值 percentile 95%
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PACE = Path(r"C:\Users\11745\Desktop\PACE-HDP-Research-20260805")
sys.path.insert(0, str(ROOT / "src"))
from w1_analysis import load_all, SEEDS  # noqa: E402

BOOT_SEED = 20260901
N_BOOT = 10000

conf = pd.read_csv(ROOT / "results" / "boundary_dart_search" / "confirmation_targets.csv")
CONF35 = set(zip(conf.target_group, conf.target_dataset))


def paired_boot(deltas, n_boot=N_BOOT, seed=BOOT_SEED):
    """配对重采样 target 差值，返回 (mean_ci_lo, mean_ci_hi, mean, median, n_pos, n_zero, n)"""
    d = np.asarray([x for x in deltas if np.isfinite(x)], dtype=float)
    n = len(d)
    if n < 2:
        return (np.nan, np.nan, np.nan, np.nan, 0, 0, n)
    rng = np.random.RandomState(seed)
    boots = np.array([d[rng.randint(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    n_pos = int((d > 0).sum())
    n_zero = int((d == 0).sum())
    return (float(lo), float(hi), float(d.mean()), float(np.median(d)), n_pos, n_zero, n)


def brier(y, s):
    return float(np.mean((np.asarray(y) - np.asarray(s)) ** 2))


def main():
    df = load_all()
    targets = sorted(df.groupby(["target_group", "target_dataset"]).groups.keys())
    dev33 = [t for t in targets if t not in CONF35]
    TAUS = (0.3, 0.4, 0.5, 0.6, 0.7)

    def stats_for(tset, label):
        print(f"\n{'='*70}\n{label}（{len(tset)} targets）\n{'='*70}")
        # F13: 各 τ 的 DART-anchor 差异率 + DART-无约束迁移 差异率 + 无约束迁移-anchor 差异率
        print("\n[F13] 决策差异率（target-level 配对，DART−anchor）")
        print(f"{'τ':>5} | {'mean Δ':>8} | {'median Δ':>8} | {'95% CI':>18} | {'Δ>0/N':>7}")
        for tau in TAUS:
            deltas = []
            for (tg, td) in tset:
                g = df[(df.target_group == tg) & (df.target_dataset == td)]
                d_pred = (g.dart_score.values >= tau).astype(int)
                a_pred = (g.anchor_score.values >= tau).astype(int)
                deltas.append((d_pred != a_pred).mean())
            lo, hi, mean, med, npos, nzero, n = paired_boot(deltas)
            print(f"{tau:>5} | {mean:>8.4f} | {med:>8.4f} | [{lo:.4f},{hi:.4f}] | {npos}/{n}")
        # 无约束迁移-anchor 直接差异率（补测，第36轮要求）
        print("\n[F13] 无约束迁移−anchor 直接差异率（补测）")
        for tau in TAUS:
            deltas = []
            for (tg, td) in tset:
                g = df[(df.target_group == tg) & (df.target_dataset == td)]
                b_pred = (g.dice_score.values >= tau).astype(int)
                a_pred = (g.anchor_score.values >= tau).astype(int)
                deltas.append((b_pred != a_pred).mean())
            lo, hi, mean, med, npos, nzero, n = paired_boot(deltas)
            print(f"{tau:>5} | mean={mean:.4f} median={med:.4f} CI=[{lo:.4f},{hi:.4f}]")

        # F15: Brier 差（DART − anchor，越小越好）
        print("\n[F15] Brier 差（DART−anchor，负值=DART更好）")
        deltas = []
        for (tg, td) in tset:
            g = df[(df.target_group == tg) & (df.target_dataset == td)]
            vals = []
            for s in SEEDS:
                gs = g[g.seed == s]
                vals.append(brier(gs.label.values, gs.dart_score.values) - brier(gs.label.values, gs.anchor_score.values))
            deltas.append(float(np.mean(vals)))
        lo, hi, mean, med, npos, nzero, n = paired_boot(deltas)
        print(f"mean={mean:.5f} median={med:.5f} CI=[{lo:.5f},{hi:.5f}] Δ<0 目标 {n - npos}/{n}（负=DART更好）")

        # F17: 翻转分解 target-level
        print("\n[F17] 翻转分解（DART vs 无约束迁移，target-level）")
        fn_rates, fp_rates = [], []
        for (tg, td) in tset:
            g = df[(df.target_group == tg) & (df.target_dataset == td)]
            b_pred = (g.dice_score.values >= 0.5).astype(int)
            a_pred = g.dart_prediction.values
            y = g.label.values
            flip = b_pred != a_pred
            fn_rates.append(((flip) & (y == 1) & (b_pred == 0)).sum() / max(1, (y == 1).sum()))
            fp_rates.append(((flip) & (y == 0) & (b_pred == 0)).sum() / max(1, (y == 0).sum()))
        for name, rates in [("FN↑率(真缺陷→漏检)", fn_rates), ("FP↓率(真干净→放行)", fp_rates)]:
            lo, hi, mean, med, npos, nzero, n = paired_boot(rates)
            print(f"{name}: mean={mean:.4f} median={med:.4f} CI=[{lo:.4f},{hi:.4f}]")

    # 35 主检验 + 68 exploratory
    stats_for(list(CONF35), "35 独立确认集（主检验）")
    stats_for(targets, "68 全量（exploratory）")

    print("\nDONE")


if __name__ == "__main__":
    main()
