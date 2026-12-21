#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T2 剩余项：F13 阈值偏移敏感性 + F15 校准代价
F13：τ ∈ {0.3,0.4,0.5,0.6,0.7} 下 DART vs 无约束迁移的决策差异率（保证何时失效）
F15：DART 投影后分数 vs anchor 概率分数的 Brier/ECE 校准退化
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


def brier(y, s):
    return float(np.mean((np.asarray(y) - np.asarray(s)) ** 2))


def ece(y, s, n_bins=10):
    y = np.asarray(y); s = np.asarray(s)
    bins = np.percentile(s, np.linspace(0, 100, n_bins + 1))
    bins[-1] += 1e-9
    idx = np.digitize(s, bins) - 1
    e = 0.0; n = len(y)
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 0:
            e += (m.sum() / n) * abs(np.mean(s[m]) - np.mean(y[m]))
    return float(e)


def main():
    df = load_all()
    targets = sorted(df.groupby(["target_group", "target_dataset"]).groups.keys())
    TAUS = (0.3, 0.4, 0.5, 0.6, 0.7)

    print("=== F13 阈值偏移敏感性 ===")
    print("（DART vs 无约束迁移的决策差异率，作为部署阈值 τ 的函数）")
    for tau in TAUS:
        diffs = []
        for (tg, td) in targets:
            g = df[(df.target_group == tg) & (df.target_dataset == td)]
            d_pred = (g.dart_score.values >= tau).astype(int)
            b_pred = (g.dice_score.values >= tau).astype(int)
            a_pred = (g.anchor_score.values >= tau).astype(int)
            # DART vs 无约束迁移 差异率
            diffs.append((d_pred != b_pred).mean())
            # 额外：DART vs anchor 差异率（保证是否成立）
        print(f"  τ={tau}: DART vs 无约束迁移差异率 median={np.median(diffs):.4f}")
    # τ=0.5 时 DART vs anchor 应该 0（决策不变保证）
    print("\n  DART vs anchor 差异率（验证决策不变保证）:")
    for tau in TAUS:
        da_diffs = []
        for (tg, td) in targets:
            g = df[(df.target_group == tg) & (df.target_dataset == td)]
            d_pred = (g.dart_score.values >= tau).astype(int)
            a_pred = (g.anchor_score.values >= tau).astype(int)
            da_diffs.append((d_pred != a_pred).mean())
        print(f"  τ={tau}: DART vs anchor 差异率 median={np.median(da_diffs):.4f}")

    print("\n=== F15 校准代价 ===")
    print("（Brier / ECE，anchor 概率分数 vs DART 投影分数）")
    brier_a, brier_d, ece_a, ece_d = [], [], [], []
    for (tg, td) in targets:
        g = df[(df.target_group == tg) & (df.target_dataset == td)]
        for s in SEEDS:
            gs = g[g.seed == s]
            y = gs.label.values
            brier_a.append(brier(y, gs.anchor_score.values))
            brier_d.append(brier(y, gs.dart_score.values))
            ece_a.append(ece(y, gs.anchor_score.values))
            ece_d.append(ece(y, gs.dart_score.values))
    print(f"Brier: anchor={np.mean(brier_a):.4f} | DART={np.mean(brier_d):.4f}（越大越差）")
    print(f"ECE:   anchor={np.mean(ece_a):.4f} | DART={np.mean(ece_d):.4f}（越大越差）")

    print("\nDONE")


if __name__ == "__main__":
    main()
