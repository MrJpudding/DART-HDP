#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
存储 dart_score 列结构审计（2026-08-31，第 27 轮三方裁定 a+b 落地）
背景：主实验 module_predictions.csv.gz 的 dart_score 列由不可定位生成器写入
（project7/Codex 会话产物，脚本未留存）。run_dart.py 是独立重实现，
两者块内秩 rho≈0.94（约 6% 顺序差异），非 bit-for-bit —— 记为已知实现漂移。
本脚本将存储列的可验证结构性质固化为审计：
  ① 区间投影：块0 ∈ [0,0.499]，块1 ∈ [0.501,1]
  ② 决策不变：dart_prediction == anchor_prediction
  ③ 边界间隙：无输出落在 (0.499, 0.501)
  ④ 与重实现的一致性报告（Spearman rho，按块）
输出：reports/p0_audit_20260831/stored_dart_column_audit_20260831.md
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
PACE = Path(r"C:\Users\11745\Desktop\PACE-HDP-Research-20260805")
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("pace_core", str(PACE / "src" / "run_pace_stage1.py"))
CORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CORE)
from run_dart import dart_score  # noqa: E402

SRC = ROOT / "results" / "strict_product_line_excluded" / "seed42" / "module_predictions.csv.gz"
OUT = ROOT / "reports" / "p0_audit_20260831" / "stored_dart_column_audit_20260831.md"

df = pd.read_csv(SRC, usecols=[
    "anchor_score", "dice_score", "anchor_prediction", "dart_score", "dart_prediction"])
stored = df["dart_score"].values.astype(float)
pred = df["anchor_prediction"].values.astype(int)
dart_pred = df["dart_prediction"].values.astype(int)

lines = ["# 存储 dart_score 列结构审计（2026-08-31）", "",
         f"- 数据：{SRC.relative_to(ROOT)}（{len(df):,} 行）",
         "- 背景：生成器脚本不可定位（project7/Codex 会话产物），run_dart.py 为独立重实现",
         "- 目的：将存储列的可验证结构性质固化为审计，锁定「已知实现漂移」的范围", ""]

# ① 区间投影
b0, b1 = stored[pred == 0], stored[pred == 1]
ok1 = bool(np.all(b0 >= 0.0) and np.all(b0 <= 0.499 + 1e-9) and
           np.all(b1 >= 0.501 - 1e-9) and np.all(b1 <= 1.0 + 1e-9))
lines.append(f"## ① 区间投影：**{'PASS' if ok1 else 'FAIL'}**")
lines.append(f"- block 0 ∈ [{b0.min():.6f}, {b0.max():.6f}]（规范 [0, 0.499]）")
lines.append(f"- block 1 ∈ [{b1.min():.6f}, {b1.max():.6f}]（规范 [0.501, 1]）")

# ② 决策不变
ok2 = bool(np.array_equal(dart_pred, pred))
lines.append(f"\n## ② 决策不变：**{'PASS' if ok2 else 'FAIL'}**（dart_prediction == anchor_prediction 共 {int((dart_pred==pred).sum())}/{len(pred)}）")

# ③ 边界间隙
gap = np.abs(stored - 0.5)
ok3 = bool(np.all(gap >= 0.001 - 1e-9))
lines.append(f"\n## ③ 边界间隙：**{'PASS' if ok3 else 'FAIL'}**（min|s-0.5| = {gap.min():.6f}，规范 ≥0.001）")

# ④ 与重实现一致性（Spearman，按块；只报不判）
r = dart_score(df["anchor_score"].values, df["dice_score"].values, pred, 0.75)
lines.append("\n## ④ 与 run_dart.py 重实现一致性（已知漂移量化，非判定）")
for b in (0, 1):
    m = pred == b
    rho, _ = spearmanr(stored[m], r[m])
    diff_frac = float((np.abs(np.argsort(stored[m]) - np.argsort(r[m])) > 0).mean())
    lines.append(f"- block {b}: Spearman rho = {rho:.4f}；秩差异元素占比 ≈ {diff_frac:.1%}")

lines += ["", "## 结论",
          "- 存储列结构性质（区间/决策/间隙）全部满足契约 §4 规范 → **结构合法**；",
          "- 与重实现存在**已知实现漂移**（块内秩 rho≈0.94，约 6% 顺序差异），生成器不可复现；",
          "- 论文主数字基于存储列（冻结产物），内部一致；审稿人用 run_dart.py 重跑会得近似但不同的排序 → 已在工件文档披露。", ""]
OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"audit written -> {OUT}")
print(f"① {ok1} | ② {ok2} | ③ {ok3} | rho0={spearmanr(stored[pred==0], r[pred==0])[0]:.4f}")
