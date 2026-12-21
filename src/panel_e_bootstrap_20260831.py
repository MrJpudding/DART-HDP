#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Panel E（external-target-panel-15）产品线级 cluster bootstrap + leave-one-product-line-out
规格（第 19 轮锁定）：主证据 = 产品线级 paired delta + cluster bootstrap CI（N_cluster=15,
10000 次, seed=20260813）；Wilcoxon 仅历史口径；LOPO 15 行全报告。
数据：results/dart_seed42_and_external/external_15x10_run_metrics.csv（150 = 15×10）
"""
import csv
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = os.path.join(ROOT, "results", "dart_seed42_and_external", "external_15x10_run_metrics.csv")
OUT_DIR = os.path.join(ROOT, "reports", "p0_audit_20260831")
BOOTSTRAP_SEED = 20260813
N_BOOT = 10000

# 1. 读数据，按 target（=产品线）聚合 10 种子均值
lines = {}
with open(METRICS, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        key = (row["target_group"], row["target_dataset"])
        lines.setdefault(key, []).append(
            (float(row["delta_auc"]), float(row["delta_auc_pr"]))
        )

assert len(lines) == 15, len(lines)
pl_deltas = {}
for key, deltas in lines.items():
    assert len(deltas) == 10, (key, len(deltas))
    pl_deltas[key] = (sum(d for d, _ in deltas) / 10, sum(p for _, p in deltas) / 10)

pl_names = sorted(pl_deltas.keys())
mean_auc = sum(v[0] for v in pl_deltas.values()) / 15
mean_aucpr = sum(v[1] for v in pl_deltas.values()) / 15
print(f"产品线数: {len(pl_names)} | 种子/线: 10")
print(f"观测均值 ΔAUC = {mean_auc:.4f} | ΔAUC-PR = {mean_aucpr:.4f}")

# 2. cluster bootstrap（按产品线重采样）
import random
rng = random.Random(BOOTSTRAP_SEED)
boot_auc, boot_aucpr = [], []
for _ in range(N_BOOT):
    idx = [rng.randrange(15) for _ in range(15)]
    boot_auc.append(sum(pl_deltas[pl_names[i]][0] for i in idx) / 15)
    boot_aucpr.append(sum(pl_deltas[pl_names[i]][1] for i in idx) / 15)
boot_auc.sort(); boot_aucpr.sort()

def ci(vals, lo=0.025, hi=0.975):
    n = len(vals)
    return vals[int(lo * n)], vals[int(hi * n)]

ci_auc, ci_aucpr = ci(boot_auc), ci(boot_aucpr)
cross_auc = ci_auc[0] < 0 < ci_auc[1]
cross_aucpr = ci_aucpr[0] < 0 < ci_aucpr[1]
sign_auc = sum(1 for v in boot_auc if (v > 0) == (mean_auc > 0)) / N_BOOT
sign_aucpr = sum(1 for v in boot_aucpr if (v > 0) == (mean_aucpr > 0)) / N_BOOT
print(f"ΔAUC  CI=[{ci_auc[0]:.4f}, {ci_auc[1]:.4f}] 跨零={cross_auc}  sign一致率={sign_auc:.3f}")
print(f"ΔAUC-PR CI=[{ci_aucpr[0]:.4f}, {ci_aucpr[1]:.4f}] 跨零={cross_aucpr}  sign一致率={sign_aucpr:.3f}")

# 3. leave-one-product-line-out
lopo = []
for removed in pl_names:
    rest = [k for k in pl_names if k != removed]
    m_auc = sum(pl_deltas[k][0] for k in rest) / 14
    m_aucpr = sum(pl_deltas[k][1] for k in rest) / 14
    # 删除后 bootstrap CI（5000 次够 LOPO 敏感性）
    b_auc, b_aucpr = [], []
    rr = random.Random(BOOTSTRAP_SEED + len(lopo))
    for _ in range(5000):
        idx = [rr.randrange(14) for _ in range(14)]
        b_auc.append(sum(pl_deltas[rest[i]][0] for i in idx) / 14)
        b_aucpr.append(sum(pl_deltas[rest[i]][1] for i in idx) / 14)
    b_auc.sort(); b_aucpr.sort()
    c_auc, c_aucpr = ci(b_auc), ci(b_aucpr)
    lopo.append({
        "removed": "/".join(removed),
        "delta_auc": round(m_auc, 4),
        "delta_auc_pr": round(m_aucpr, 4),
        "sign_preserved_auc": (m_auc > 0) == (mean_auc > 0),
        "sign_preserved_aucpr": (m_aucpr > 0) == (mean_aucpr > 0),
        "ci_auc": f"[{c_auc[0]:.4f},{c_auc[1]:.4f}]",
        "ci_aucpr": f"[{c_aucpr[0]:.4f},{c_aucpr[1]:.4f}]",
        "ci_crosses_zero_auc": c_auc[0] < 0 < c_auc[1],
        "ci_crosses_zero_aucpr": c_aucpr[0] < 0 < c_aucpr[1],
    })

flip_auc = sum(1 for r in lopo if not r["sign_preserved_auc"])
flip_aucpr = sum(1 for r in lopo if not r["sign_preserved_aucpr"])
cz_auc = sum(1 for r in lopo if r["ci_crosses_zero_auc"])
cz_aucpr = sum(1 for r in lopo if r["ci_crosses_zero_aucpr"])
print(f"LOPO: 方向翻转 AUC={flip_auc}/15, AUC-PR={flip_aucpr}/15 | CI跨零 AUC={cz_auc}/15, AUC-PR={cz_aucpr}/15")

# 4. 输出
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "panel_e_lopo.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(lopo[0].keys()))
    w.writeheader()
    w.writerows(lopo)

md = [
    "# Panel E 产品线级 cluster bootstrap + LOPO（2026-08-31）",
    "",
    f"- 数据：external_15x10_run_metrics.csv（15 产品线 × 10 种子）",
    f"- 推断单位：产品线（N_cluster=15）；种子先平均；bootstrap {N_BOOT} 次 seed={BOOTSTRAP_SEED}",
    f"- 观测均值：ΔAUC = **{mean_auc:.4f}** ｜ ΔAUC-PR = **{mean_aucpr:.4f}**",
    "",
    "| 指标 | 95% CI（产品线级） | 跨零 | sign 一致率 |",
    "|---|---|---|---|",
    f"| ΔAUC | [{ci_auc[0]:.4f}, {ci_auc[1]:.4f}] | {cross_auc} | {sign_auc:.3f} |",
    f"| ΔAUC-PR | [{ci_aucpr[0]:.4f}, {ci_aucpr[1]:.4f}] | {cross_aucpr} | {sign_aucpr:.3f} |",
    "",
    "## LOPO（删一个产品线）",
    f"- 方向翻转：ΔAUC **{flip_auc}/15**，ΔAUC-PR **{flip_aucpr}/15**",
    f"- CI 跨零：ΔAUC **{cz_auc}/15**，ΔAUC-PR **{cz_aucpr}/15**",
    "",
    "| 删除产品线 | ΔAUC | ΔAUC-PR | sign保留(AUC/AUC-PR) | CI跨零(AUC/AUC-PR) |",
    "|---|---|---|---|---|",
]
for r in lopo:
    md.append(f"| {r['removed']} | {r['delta_auc']} | {r['delta_auc_pr']} | {r['sign_preserved_auc']}/{r['sign_preserved_aucpr']} | {r['ci_crosses_zero_auc']}/{r['ci_crosses_zero_aucpr']} |")
md.append("")
md.append("> 注：本表为机制性重算（不重跑模型），Wilcoxon p=0.0181/0.00018 保留为历史口径（§6.8）。")
with open(os.path.join(OUT_DIR, "panel_e_bootstrap_results.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")
print(f"已输出 -> {os.path.join(OUT_DIR, 'panel_e_bootstrap_results.md')} / panel_e_lopo.csv")
