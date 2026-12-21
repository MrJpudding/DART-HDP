#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P4-0 无标签 Ranker 诊断（2026-08-31）：块内排序质量 + pair 改变归因
数据：results/strict_product_line_excluded/seed42/module_predictions.csv.gz（16 列组件分数）
仅用无标签量：anchor_score / dice_score / dart_score / anchor_prediction。
P4-1（带标签解释性分析）另行执行，且禁止用于改模型/w/主终点。
"""
import gzip
import csv
import math
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "results", "strict_product_line_excluded", "seed42", "module_predictions.csv.gz")
OUT = os.path.join(ROOT, "reports", "p0_audit_20260831", "p4_0_ranker_diagnosis.md")

def kendall_tau(a, b):
    """O(n log n) 无平局/带平局 Kendall tau（用同序对/逆序对计数近似）。"""
    n = len(a)
    if n < 2:
        return float("nan")
    order = sorted(range(n), key=lambda i: (a[i], i))
    # 计算 b 在按 a 排序后的逆序数（含 tie 校正：允许 b 相等）
    # 简化：用 scipy 不可用时退化为 O(n^2)（块通常 <2000，可接受）
    concord = discord = 0
    for i in range(n):
        ai, bi = a[order[i]], b[order[i]]
        for j in range(i + 1, n):
            bj = b[order[j]]
            if bi < bj:
                concord += 1
            elif bi > bj:
                discord += 1
            # bi == bj: tie, 不计
    total = concord + discord
    return (concord - discord) / total if total else float("nan")

def spearman(a, b):
    n = len(a)
    if n < 2:
        return float("nan")
    ra = {v: i for i, v in enumerate(sorted(set(a)))}
    rb = {v: i for i, v in enumerate(sorted(set(b)))}
    # 平均秩（ties 用平均）
    def ranks(vals):
        s = sorted(vals)
        rank = {}
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                rank[s[k]] = avg
            i = j + 1
        return [rank[v] for v in vals]
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = math.sqrt(sum((x - ma) ** 2 for x in ra))
    db = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return num / (da * db) if da and db else float("nan")

def pair_change_fraction(anchor, dart):
    """块内相对顺序改变的 pair 比例（anchor 序 vs dart 序）。"""
    n = len(anchor)
    if n < 2:
        return 0.0
    order_a = sorted(range(n), key=lambda i: (anchor[i], i))
    pos_a = {v: i for i, v in enumerate(order_a)}
    changed = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1
            # 按 anchor 序：i 在 j 前意味着 pos_a[i] < pos_a[j]（恒真，因为 i<j 在 order_a 里）
            if dart[order_a[i]] > dart[order_a[j]]:
                changed += 1
            elif dart[order_a[i]] == dart[order_a[j]]:
                # 平局：半计（与论文 tie 半 credit 一致）
                changed += 0.5
    return changed / total if total else 0.0

targets = defaultdict(lambda: {"B0": [], "B1": []})
with gzip.open(PATH, "rt", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        key = (row["target_group"], row["target_dataset"])
        block = "B1" if row["anchor_prediction"] == "1" else "B0"
        targets[key][block].append((float(row["anchor_score"]), float(row["dice_score"]), float(row["dart_score"])))

agg = {"tau_ad": [], "tau_rd": [], "rho_ad": [], "rho_rd": [], "pair_change": [], "n_mod": []}
per_target = []
for key, blocks in sorted(targets.items()):
    for bname in ("B0", "B1"):
        rows = blocks[bname]
        if len(rows) < 2:
            continue
        a = [r[0] for r in rows]; d = [r[2] for r in rows]; t = [r[1] for r in rows]
        tau_ad = kendall_tau(a, d); tau_rd = kendall_tau(t, d)
        rho_ad = spearman(a, d); rho_rd = spearman(t, d)
        pc = pair_change_fraction(a, d)
        agg["tau_ad"].append(tau_ad); agg["tau_rd"].append(tau_rd)
        agg["rho_ad"].append(rho_ad); agg["rho_rd"].append(rho_rd)
        agg["pair_change"].append(pc); agg["n_mod"].append(len(rows))
        per_target.append((key, bname, len(rows), tau_ad, tau_rd, pc))

def wmean(vals, weights):
    return sum(v * w for v, w in zip(vals, weights)) / sum(weights)

lines = ["# P4-0 无标签 Ranker 诊断（seed42，2026-08-31）", "",
         "- 数据：strict_product_line_excluded/seed42/module_predictions.csv.gz（68 目标 × 2 块）",
         "- 指标：块内 Kendall-τ / Spearman（anchor→dart、ranker→dart）+ pair 相对顺序改变比例",
         "- 性质：无标签诊断（P4-0），不用于改模型/w/主终点；带标签归因属 P4-1 另行执行", ""]
w = agg["n_mod"]
lines += ["| 指标 | 加权均值 | 中位数 | 目标块数 |", "|---|---|---|---|"]
lines.append(f"| Kendall-τ (anchor→dart) | {wmean(agg['tau_ad'], w):.4f} | {sorted(agg['tau_ad'])[len(agg['tau_ad'])//2]:.4f} | {len(agg['tau_ad'])} |")
lines.append(f"| Kendall-τ (ranker→dart) | {wmean(agg['tau_rd'], w):.4f} | {sorted(agg['tau_rd'])[len(agg['tau_rd'])//2]:.4f} | {len(agg['tau_rd'])} |")
lines.append(f"| Spearman (anchor→dart) | {wmean(agg['rho_ad'], w):.4f} | {sorted(agg['rho_ad'])[len(agg['rho_ad'])//2]:.4f} | {len(agg['rho_ad'])} |")
lines.append(f"| Spearman (ranker→dart) | {wmean(agg['rho_rd'], w):.4f} | {sorted(agg['rho_rd'])[len(agg['rho_rd'])//2]:.4f} | {len(agg['rho_rd'])} |")
lines.append(f"| pair 相对顺序改变比例 | {wmean(agg['pair_change'], w):.4f} | {sorted(agg['pair_change'])[len(agg['pair_change'])//2]:.4f} | {len(agg['pair_change'])} |")
lines += ["", "## 解读要点", "",
          "- anchor→dart 相关性高 = 算子保留了 anchor 大部分块内顺序；ranker→dart 相关性反映 ranker 对最终顺序的贡献",
          "- pair 改变比例 = 算子实际改动的排序对比例；结合 P4-1 的方向正确率可归因 ranker 信号强度",
          "- 单实例块（n<2）不进入统计；空块不出现（严格运行已断言）"]
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"已输出 -> {OUT}")
print(f"加权均值: tau_ad={wmean(agg['tau_ad'], w):.4f} tau_rd={wmean(agg['tau_rd'], w):.4f} rho_ad={wmean(agg['rho_ad'], w):.4f} rho_rd={wmean(agg['rho_rd'], w):.4f} pair_change={wmean(agg['pair_change'], w):.4f}")
