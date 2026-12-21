#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
W1 阻断项补齐：B1(F17翻转分解) + B2(F18公式/不可达/敏感性) + B3(F16置换设定) + B4(35集复核)
规格：第 34 轮三方裁定（补齐前不锁稿）
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
PACE = Path(r"C:\Users\11745\Desktop\PACE-HDP-Research-20260805")
DATA_DIR = ROOT / "results" / "strict_product_line_excluded"
SEEDS = (11, 23, 37, 42, 53, 67, 79, 89, 101, 113)
BOOT_SEED = 20260901

sys.path.insert(0, str(ROOT / "src"))
from w1_analysis import load_all, auc, target_auc, bcaboot  # noqa: E402

# 35 确认集清单
conf = pd.read_csv(ROOT / "results" / "boundary_dart_search" / "confirmation_targets.csv")
CONF35 = set(zip(conf.target_group, conf.target_dataset))
assert len(CONF35) == 35, len(CONF35)


def main():
    df = load_all()
    targets = sorted(df.groupby(["target_group", "target_dataset"]).groups.keys())
    dev33 = [t for t in targets if t not in CONF35]
    assert len(dev33) == 33, len(dev33)
    print(f"目标划分: 35 确认 + {len(dev33)} 开发 = 68")

    # ============ B4: 35 集关键方向复核 ============
    print("\n=== B4: 35 独立确认集关键方向复核 ===")
    for name, tset in [("35确认集", list(CONF35)), ("33开发集", dev33), ("68全量", targets)]:
        gains = []
        for (tg, td) in tset:
            g = df[(df.target_group == tg) & (df.target_dataset == td)]
            gains.append(target_auc(g, "dart_score") - target_auc(g, "anchor_score"))
        gains = [x for x in gains if np.isfinite(x)]
        lo, hi = bcaboot(gains)
        n_pos = sum(1 for x in gains if x > 0)
        print(f"{name}: ΔAUC median={np.median(gains):.4f} BCa CI=[{lo:.4f},{hi:.4f}] 正值目标 {n_pos}/{len(gains)}")

    # ============ B1: F17 三臂混淆矩阵 + 翻转方向分解 ============
    print("\n=== B1: F17 翻转方向分解（B无约束迁移 vs A DART）===")
    # 翻转方向：模块决策改变的方向分解
    fn_up = fp_down = tp_tn_change = 0
    fn_up_tg = fp_down_tg = both_tg = 0
    per_target = []
    for (tg, td) in targets:
        g = df[(df.target_group == tg) & (df.target_dataset == td)]
        b_pred = (g.dice_score.values >= 0.5).astype(int)
        a_pred = g.dart_prediction.values
        y = g.label.values
        # 翻转方向分解
        flip = b_pred != a_pred
        fn_up += ((flip) & (y == 1) & (b_pred == 0)).sum()   # 真1→预测0（FN↑）
        fp_down += ((flip) & (y == 0) & (b_pred == 0)).sum()  # 真0→预测0（FP↓）
        tp_tn_change += ((flip) & (y == 1) & (b_pred == 1)).sum() + ((flip) & (y == 0) & (b_pred == 1)).sum()
        # 每目标方向
        fn_t = ((flip) & (y == 1) & (b_pred == 0)).sum()
        fp_t = ((flip) & (y == 0) & (b_pred == 0)).sum()
        per_target.append((fn_t, fp_t))
        if fn_t > 0 and fp_t > 0:
            both_tg += 1
        elif fn_t > 0:
            fn_up_tg += 1
        elif fp_t > 0:
            fp_down_tg += 1
    total_flip = fn_up + fp_down + tp_tn_change
    print(f"总翻转模块数: {total_flip}")
    print(f"  FN↑(真缺陷→漏检): {fn_up}")
    print(f"  FP↓(真干净→放行): {fp_down}")
    print(f"  TP/TN 类变化: {tp_tn_change}")
    print(f"目标级: FN↑为主 {fn_up_tg} | FP↓为主 {fp_down_tg} | 两者兼有 {both_tg} / 68")

    # ============ B2: F18 X% 公式 + 不可达规则 + 敏感性 ============
    print("\n=== B2: F18 X% 细节 ===")
    print("公式: X% = (effort_anchor - effort_dart) / effort_anchor, effort = 达70%召回所需检查模块数（按分数降序）")
    unreachable_d = unreachable_a = 0
    total_tg = 0
    for (tg, td) in targets:
        g = df[(df.target_group == tg) & (df.target_dataset == td)]
        for s in SEEDS:
            gs = g[g.seed == s]
            y = gs.label.values
            d = gs.dart_score.values
            a = gs.anchor_score.values
            n = len(y); tot = int(y.sum())
            if tot < 1:
                continue
            total_tg += 1
            def effort(scores, frac):
                tgt = frac * tot; found = 0
                for i in np.argsort(-scores):
                    if y[i] == 1:
                        found += 1
                        if found >= tgt:
                            return i + 1
                return n  # 不可达（70% 召回需要检查全部）
            ed, ea = effort(d, 0.70), effort(a, 0.70)
            if ed >= n: unreachable_d += 1
            if ea >= n: unreachable_a += 1
    print(f"种子×目标总单元: {total_tg} | DART 不可达70%: {unreachable_d} | anchor 不可达70%: {unreachable_a}")
    # 敏感性：50%/90% 召回
    for frac in (0.50, 0.90):
        saves = []
        for (tg, td) in targets:
            g = df[(df.target_group == tg) & (df.target_dataset == td)]
            for s in SEEDS:
                gs = g[g.seed == s]
                y = gs.label.values; d = gs.dart_score.values; a = gs.anchor_score.values
                n = len(y); tot = int(y.sum())
                if tot < 1: continue
                def effort(scores):
                    tgt = frac * tot; found = 0
                    for i in np.argsort(-scores):
                        if y[i] == 1:
                            found += 1
                            if found >= tgt: return i + 1
                    return n
                ea, ed = effort(a), effort(d)
                if ea > 0 and ed < n and ea < n:
                    saves.append((ea - ed) / ea)
        print(f"  {int(frac*100)}% 召回省检查 X%: mean={np.mean(saves)*100:.1f}% median={np.median(saves)*100:.1f}% (仅可达单元)")

    # ============ B3: F16 置换设定四要素 ============
    print("\n=== B3: F16 置换设定声明 ===")
    print("置换单位: 每目标内跨 10 种子打乱 dice_score（迁移信号），保持 anchor/决策/label 不变")
    print("置换次数: N=200（p 分辨率 1/201）")
    print("检验: 单侧（观测增益 ≥ 置换零分布的比例），原假设=迁移信号无排序信息")
    print("多重比较: 单一主指标（ΔAUC dart−anchor），无需校正；声明为探索性")

    print("\nDONE")


if __name__ == "__main__":
    main()
