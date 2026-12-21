#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DART-HDP W1 排查分析：F17 无约束迁移对照 + F18 运维换算 + F16 归因对照
规格来源：第 33 轮三方共识（架构师冻结 + 评审官复核 + 执行者框架）
数据：results/strict_product_line_excluded/{seed11..113}/module_predictions.csv.gz（68 目标 × 10 种子）
三臂：A = DART(dart_score)；B = 无约束迁移(dice_score 直接替换)；C = anchor-only(anchor_score)
用法：python w1_analysis.py [f17|f18|f16|all]
"""
import importlib.util
import os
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
N_BOOT = 5000
N_PERM = 200

sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("pace_core", str(PACE / "src" / "run_pace_stage1.py"))
CORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CORE)
from run_dart import dart_score  # noqa: E402


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos = y == 1
    if pos.sum() == 0 or (~pos).sum() == 0:
        return np.nan
    r = rankdata(s, method="average")
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def load_all():
    frames = []
    for seed in SEEDS:
        p = DATA_DIR / f"seed{seed}" / "module_predictions.csv.gz"
        df = pd.read_csv(p, usecols=[
            "target_group", "target_dataset", "split_seed", "anchor_score",
            "dice_score", "dart_score", "anchor_prediction", "dart_prediction",
            "label", "p_set", "p_ptt", "p_transfer", "p_relation"])
        df["seed"] = seed
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def bcaboot(paired_deltas, n_boot=N_BOOT, seed=BOOT_SEED):
    deltas = np.asarray(paired_deltas, dtype=float)
    deltas = deltas[np.isfinite(deltas)]
    if len(deltas) < 2:
        return np.nan, np.nan
    rng = np.random.RandomState(seed)
    n = len(deltas)
    boots = np.array([deltas[rng.randint(0, n, n)].mean() for _ in range(n_boot)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def target_auc(g, col):
    """某 target 的种子平均 AUC。"""
    vals = [auc(g[g.seed == s].label.values, g[g.seed == s][col].values) for s in SEEDS]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def run_f17(df, targets):
    print("\n=== F17 无约束迁移对照 ===")
    delta_BA, delta_CA, delta_BC, gate_flip = [], [], [], []
    fn_BA, fp_BA = [], []
    for (tg, td) in targets:
        g = df[(df.target_group == tg) & (df.target_dataset == td)]
        a_auc = target_auc(g, "dart_score")
        b_auc = target_auc(g, "dice_score")
        c_auc = target_auc(g, "anchor_score")
        delta_BA.append(b_auc - a_auc)
        delta_CA.append(c_auc - a_auc)
        delta_BC.append(b_auc - c_auc)
        b_pred = (g.dice_score.values >= 0.5).astype(int)
        flip = (b_pred != g.dart_prediction.values).mean()
        gate_flip.append(flip)
        a_pred = g.dart_prediction.values
        y = g.label.values
        a_fn = ((y == 1) & (a_pred == 0)).sum()
        b_fn = ((y == 1) & (b_pred == 0)).sum()
        a_fp = ((y == 0) & (a_pred == 1)).sum()
        b_fp = ((y == 0) & (b_pred == 1)).sum()
        fn_BA.append(b_fn - a_fn)
        fp_BA.append(b_fp - a_fp)
    lo_BA, hi_BA = bcaboot(delta_BA)
    lo_CA, hi_CA = bcaboot(delta_CA)
    print(f"ΔAUC(B无约束迁移 − A DART): median={np.median(delta_BA):.4f} BCa CI=[{lo_BA:.4f},{hi_BA:.4f}]")
    print(f"ΔAUC(C anchor − A DART):     median={np.median(delta_CA):.4f} BCa CI=[{lo_CA:.4f},{hi_CA:.4f}]")
    print(f"ΔAUC(B − C 迁移相对anchor增益): median={np.median(delta_BC):.4f}")
    print(f"gate 翻转率(B vs DART): median={np.median(gate_flip):.4f}（模块级决策改变比例，跨目标）")
    print(f"ΔFN(B−A) 总和={int(sum(fn_BA))} | ΔFP(B−A) 总和={int(sum(fp_BA))}")
    print(f"目标 FN 增量比例={np.mean([x > 0 for x in fn_BA]):.2f} | FP 增量比例={np.mean([x > 0 for x in fp_BA]):.2f}")
    verdict = ("无约束迁移有显著代价(ΔAUC(B−A) CI 为负)" if hi_BA < 0
               else "无约束迁移无代价(ΔAUC(B−A) CI 为正)" if lo_BA > 0
               else "代价不显著(CI 跨零)")
    print(f"F17 判定: {verdict}")


def run_f18(df, targets):
    print("\n=== F18 效应量运维换算 ===")
    dn_20, rank_shift, recall70_save = [], [], []
    for (tg, td) in targets:
        g = df[(df.target_group == tg) & (df.target_dataset == td)]
        dn_seeds, rs_seeds, rc_seeds = [], [], []
        for s in SEEDS:
            gs = g[g.seed == s]
            d_scores = gs.dart_score.values
            a_scores = gs.anchor_score.values
            y_mod = gs.label.values
            n = len(y_mod)
            if n < 5:
                continue
            k20 = max(1, int(n * 0.20))
            d_top = set(np.argsort(-d_scores)[:k20])
            a_top = set(np.argsort(-a_scores)[:k20])
            dn_seeds.append(sum(y_mod[i] for i in d_top) - sum(y_mod[i] for i in a_top))
            def_idx = np.where(y_mod == 1)[0]
            if len(def_idx) > 0:
                d_rank = rankdata(-d_scores, method="average")
                a_rank = rankdata(-a_scores, method="average")
                rs_seeds.append(np.median(a_rank[def_idx] - d_rank[def_idx]))
            tot_def = int(y_mod.sum())
            if tot_def > 0:
                def effort(scores, frac):
                    tgt = frac * tot_def
                    found = 0
                    for i in np.argsort(-scores):
                        if y_mod[i] == 1:
                            found += 1
                            if found >= tgt:
                                return i + 1
                    return n
                ed, ea = effort(d_scores, 0.70), effort(a_scores, 0.70)
                if ea > 0:
                    rc_seeds.append((ea - ed) / ea)
        if dn_seeds:
            dn_20.append(float(np.mean(dn_seeds)))
        if rs_seeds:
            rank_shift.append(float(np.mean(rs_seeds)))
        if rc_seeds:
            recall70_save.append(float(np.mean(rc_seeds)))
    print(f"20% 预算多发现缺陷 ΔN: mean={np.mean(dn_20):.2f}（每目标，10种子平均）")
    print(f"缺陷模块秩位前移 M: mean={np.mean(rank_shift):.2f}（median Δrank，正值=前移）")
    print(f"达70%召回省检查量 X%: mean={np.mean(recall70_save)*100:.2f}%")


def run_f16(df, targets):
    print("\n=== F16 归因对照 ===")
    # 观测增益（DART vs anchor）
    obs_gains = []
    for (tg, td) in targets:
        g = df[(df.target_group == tg) & (df.target_dataset == td)]
        obs_gains.append(target_auc(g, "dart_score") - target_auc(g, "anchor_score"))
    obs = float(np.median([x for x in obs_gains if np.isfinite(x)]))

    # 随机置换（打乱 target 内 transfer，重算 DART）
    perm_medians = []
    for _ in range(N_PERM):
        gains = []
        for (tg, td) in targets:
            g = df[(df.target_group == tg) & (df.target_dataset == td)].copy()
            shuf = np.random.permutation(g.dice_score.values)
            a_aucs, d_aucs = [], []
            for s in SEEDS:
                gs = g[g.seed == s]
                mask = (g.seed == s).values
                pred = gs.anchor_prediction.values.astype(int)
                try:
                    ds = dart_score(gs.anchor_score.values, shuf[mask], pred, 0.75)
                except ValueError:
                    ds = shuf[mask]
                a_aucs.append(auc(gs.label.values, gs.anchor_score.values))
                d_aucs.append(auc(gs.label.values, ds))
            a_aucs = [v for v in a_aucs if np.isfinite(v)]
            d_aucs = [v for v in d_aucs if np.isfinite(v)]
            if a_aucs and d_aucs:
                gains.append(np.mean(d_aucs) - np.mean(a_aucs))
        if gains:
            perm_medians.append(np.median(gains))
    perm_medians = np.array(perm_medians)
    p_perm = (np.sum(perm_medians >= obs) + 1) / (len(perm_medians) + 1)
    print(f"观测 DART 增益 median={obs:.4f} | 置换零分布 median={np.median(perm_medians):.4f} | p={p_perm:.4f}")

    # 替代 ranker：p_set 替换 dice_score
    gains_set = []
    for (tg, td) in targets:
        g = df[(df.target_group == tg) & (df.target_dataset == td)]
        gains_set.append(target_auc(g, "p_set") - target_auc(g, "anchor_score"))
    print(f"替代 ranker(p_set) 增益 median={np.median([x for x in gains_set if np.isfinite(x)]):.4f}（对比 dice 观测 {obs:.4f}）")

    # oracle 秩：按 label 完美排序
    oracle_gains = []
    for (tg, td) in targets:
        g = df[(df.target_group == tg) & (df.target_dataset == td)]
        a_auc = target_auc(g, "anchor_score")
        o_auc = np.mean([auc(g[g.seed == s].label.values, g[g.seed == s].label.values) for s in SEEDS])
        oracle_gains.append(o_auc - a_auc)
    headroom = float(np.median([x for x in oracle_gains if np.isfinite(x)]))
    frac = obs / headroom if headroom > 0 else np.nan
    print(f"oracle 上界 headroom median={headroom:.4f} | DART 占 oracle 余量比例={frac:.3f}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    print("加载 10 种子数据...")
    df = load_all()
    print(f"总模块行数: {len(df):,} | 目标数: {df.groupby(['target_group','target_dataset']).ngroups}")
    targets = sorted(df.groupby(["target_group", "target_dataset"]).groups.keys())
    if which in ("f17", "all"):
        run_f17(df, targets)
    if which in ("f18", "all"):
        run_f18(df, targets)
    if which in ("f16", "all"):
        run_f16(df, targets)
    print("\nDONE")
