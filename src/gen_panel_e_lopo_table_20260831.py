#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Panel E LOPO 补充材料表生成（2026-08-31）
只读 panel_e_lopo.csv（由已锁定的 panel_e_bootstrap_20260831.py 生成，签署后重算产物），
格式化为主文附录 LaTeX 表。不重算任何统计量。
"""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "reports", "p0_audit_20260831", "panel_e_lopo.csv")
OUT = os.path.join(
    ROOT, "manuscript_ieee_tse_productline_revision_20260813_hierarchy",
    "tables", "panel_e_lopo.tex")

rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
assert len(rows) == 15, len(rows)

def esc(s):
    return s.replace("_", "\\_")

lines = [
    "\\begin{table*}[t]",
    "\\centering",
    "\\scriptsize",
    "\\setlength{\\tabcolsep}{3pt}",
    "\\caption{Leave-one-product-line-out details for Panel~E (Section~\\ref{sec:panel_e}). Each row removes one product line and recomputes the product-line-level paired delta and its 95\\% cluster-bootstrap interval (5{,}000 resamples, fixed seed; the aggregate analysis uses 10{,}000). Removing any single product line preserves the sign of both deltas, and no leave-one-out interval crosses zero.}",
    "\\label{tab:panel_e_lopo}",
    "\\resizebox{\\textwidth}{!}{%",
    "\\begin{tabular}{lp{4.2cm}ccccc}",
    "\\toprule",
    "Removed product line & $\\Delta$AUC & $\\Delta$AUC-PR & Sign kept (AUC/AUC-PR) & CI crosses zero (AUC/AUC-PR) \\\\",
    "\\midrule",
]
for r in rows:
    auc = f"{float(r['delta_auc']):.4f}"
    aucpr = f"{float(r['delta_auc_pr']):.4f}"
    sign = f"{r['sign_preserved_auc']}/{r['sign_preserved_aucpr']}"
    cz = f"{r['ci_crosses_zero_auc']}/{r['ci_crosses_zero_aucpr']}"
    lines.append(f"{esc(r['removed'])} & {auc} & {aucpr} & {sign} & {cz} \\\\")
lines += [
    "\\bottomrule",
    "\\end{tabular}%",
    "}",
    "\\end{table*}",
    "",
]

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"生成 {len(rows)} 行 -> {OUT}")
