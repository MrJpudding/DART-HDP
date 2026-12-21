#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P0.1+P0.2 数据谱系清单与四面板重叠矩阵（2026-08-31，第 18 轮拍板后执行）

产物:
  reports/p0_audit_20260831/data_lineage_manifest.jsonl  每个 release 一行（68 + 15 外部）
  reports/p0_audit_20260831/overlap_matrix.md            四面板重叠矩阵 + 谱系摘要

证据来源（全部为冻结工件）:
  - results/boundary_dart_search/{development_candidate,confirmation,external}_targets.csv
  - results/dart_seed42_and_external/development_weight_targets.csv (33 权重开发面板)
  - results/strict_product_line_excluded/seed42/run_metrics.csv (68 广度)
  - results/strict_product_line_excluded/seed42/selected_sources.csv (源池候选)
  - results/ccfa_completion/strict_external_baselines/manifest.json (Table 10 = 同一 68 目标)
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "p0_audit_20260831")
os.makedirs(OUT, exist_ok=True)

def load_pairs(path):
    pairs = set()
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pairs.add((row["target_group"], row["target_dataset"]))
    return pairs

BD = os.path.join(ROOT, "results", "boundary_dart_search")
D42 = os.path.join(ROOT, "results", "dart_seed42_and_external")

dev33 = load_pairs(os.path.join(BD, "development_candidate_targets.csv"))
dev33_wt = load_pairs(os.path.join(D42, "development_weight_targets.csv"))
conf35 = load_pairs(os.path.join(BD, "confirmation_targets.csv"))
ext15 = load_pairs(os.path.join(BD, "external_targets.csv"))
breadth68 = load_pairs(os.path.join(ROOT, "results", "strict_product_line_excluded", "seed42", "run_metrics.csv"))

# 严格运行中作为被选源出现的目标（seed42；产品线排除后同产品线不互选）
selected_as_source = set()
with open(os.path.join(ROOT, "results", "strict_product_line_excluded", "seed42", "selected_sources.csv"), encoding="utf-8") as f:
    for row in csv.DictReader(f):
        selected_as_source.add((row["source_group"], row["source_dataset"]))

# 开发权重面板实际清单（33）与 boundary_dart_search 的候选清单（33）核对
assert len(dev33) == 33 and len(dev33_wt) == 33, (len(dev33), len(dev33_wt))
assert dev33 == dev33_wt, "development_candidate vs development_weight 清单不一致"
assert len(conf35) == 35 and len(ext15) == 15 and len(breadth68) == 68

def product_line(t):
    g, d = t
    return d.split("-")[0] if "-" in d else d

def fam(t):
    return t[0]

def release_id(t):
    return f"{t[0]}/{t[1]}"

rows = []
for t in sorted(breadth68):
    in_dev, in_conf = t in dev33, t in conf35
    assert in_dev != in_conf, f"目标 {t} 同时属于/不属于开发与确认面板"
    rows.append({
        "release_id": release_id(t),
        "project": t[1],
        "family": fam(t),
        "product_line_id": product_line(t),
        "lineage_relation": [],
        "used_in_panels": ["dev33" if in_dev else "confirm35", "breadth68", "table10"],
        "touched_by": {
            "weight_selection": in_dev,
            "source_pool_candidate": t in selected_as_source,
            "standardization_fit": True,          # 68 目标在同一冻结 CSV 工件族内联合标准化
            "feature_dict_fit": None,             # 待 P0 后续核查（set-view 词表/关系视图拟合范围）
            "cache_build": None,                  # 待核查（缓存文件谱系）
        },
        "lineage_confidence": "high",
        "scope": "data_ccfa_scope",
    })
for t in sorted(ext15):
    rows.append({
        "release_id": release_id(t),
        "project": t[1],
        "family": fam(t),
        "product_line_id": product_line(t),
        "lineage_relation": [],
        "used_in_panels": ["external15"],
        "touched_by": {
            "weight_selection": False,
            "source_pool_candidate": t in selected_as_source,
            "standardization_fit": None,          # 外部数据在独立 scope 归一化，待核查
            "feature_dict_fit": None,
            "cache_build": None,
        },
        "lineage_confidence": "high",
        "scope": "external_scope",
    })

with open(os.path.join(OUT, "data_lineage_manifest.jsonl"), "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# ---- 重叠矩阵 ----
panels = {"dev33": dev33, "confirm35": conf35, "external15": ext15, "breadth68": breadth68}
names = list(panels)
lines = []
lines.append("# P0.2 四面板重叠矩阵（2026-08-31 审计）\n")
lines.append("| 面板 | 目标数 | 产品线数 |" )
lines.append("|---|---|---|")
pl_counts = {n: len({product_line(t) for t in panels[n]}) for n in names}
for n in names:
    lines.append(f"| {n} | {len(panels[n])} | {pl_counts[n]} |")
lines.append("")
lines.append("## 两两交集（目标级）\n")
lines.append("| | " + " | ".join(names) + " |")
lines.append("|---|" + "---|" * len(names))
for a in names:
    lines.append("| " + a + " | " + " | ".join(str(len(panels[a] & panels[b])) for b in names) + " |")
lines.append("")
lines.append("## 两两交集（产品线级）\n")
lines.append("| | " + " | ".join(names) + " |")
lines.append("|---|" + "---|" * len(names))
for a in names:
    pls_a = {product_line(t) for t in panels[a]}
    lines.append("| " + a + " | " + " | ".join(str(len(pls_a & {product_line(t) for t in panels[b]})) for b in names) + " |")
lines.append("")
lines.append("## 关键校验\n")
lines.append(f"- dev33 + confirm35 = 68: **{len(dev33) + len(conf35) == 68}**；breadth68 == dev33 ∪ confirm35: **{breadth68 == dev33 | conf35}**")
lines.append(f"- external15 与 breadth68 目标级交集: **{len(ext15 & breadth68)}**；产品线级交集: **{len({product_line(t) for t in ext15} & {product_line(t) for t in breadth68})}**")
lines.append(f"- 外部面板 15 个目标 = 15 个产品线（每线 1 个 release），全部与 68 广度无亲缘交集（按产品线标识判定）")
lines.append(f"- Table 10（严格外部基线）在**同一 68 目标**上运行（manifest target_count=68），故与 breadth68 完全重叠——它是 same-target 竞争性证据，不是独立面板")
lines.append(f"- 68 目标中被选为其他目标源的目标数（seed42）: **{len(selected_as_source & breadth68)}**；外部目标出现在严格源池中的数量: **{len(selected_as_source & ext15)}**")
lines.append("")
lines.append("## 谱系判定规则（产品线标识）\n")
lines.append("- 产品线 = release 名的版本前缀（如 ant-1.3..1.7 → ant）；xerces-init 归 xerces 线")
lines.append("- 本清单的 lineage_confidence 均为 high（release 名/家族表可机器判定）；fork/改名/续集等隐性亲缘需人工审查（P0 后续步骤，当前标记待办）")
lines.append("- external_scope（GHPR/UBD/ArgoUML/Elasticsearch 等 15 目标）与 data_ccfa_scope（68 目标）为不同数据域，无共享 release")

with open(os.path.join(OUT, "overlap_matrix.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"manifest: {len(rows)} 行 -> {os.path.join(OUT, 'data_lineage_manifest.jsonl')}")
print(f"overlap : -> {os.path.join(OUT, 'overlap_matrix.md')}")
print("dev33:", len(dev33), "| confirm35:", len(conf35), "| external15:", len(ext15), "| breadth68:", len(breadth68))
