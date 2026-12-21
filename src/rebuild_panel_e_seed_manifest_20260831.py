#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Panel E 逐种子 manifest 重建（2026-08-31，第24轮跟踪项，72h 时限）
record_origin = reconstructed_from_retained_logs（run_diagnostics.csv 为原始运行时记录，
逐种子 manifest 文件本身不存在，由本脚本从原始记录重建）。
输入：
  - CARR results/external_15x10/run_diagnostics.csv（150 行原始记录）
  - TTCF 锁定 JSON（seeds/targets/feature_sha256/prediction_sha256）
输出：
  - reports/p0_audit_20260831/panel_e_seed_manifest_rebuild.jsonl（150 行）
  - reports/p0_audit_20260831/panel_e_seed_manifest_rebuild.sha256（脚本+输出哈希）
"""
import csv
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARR = r"C:\Users\11745\Desktop\CARR-HDP-Research-20260805"
LOCK = (r"C:\Users\11745\Documents\Codex\2026-07-28\outputs-project7-resume-prompt-md\work"
        r"\tac_tbts_experiment\external_positive_tail_tg_fusion_ood_gate_prediction_lock"
        r"\POSITIVE_TAIL_TG_FUSION_PREDICTION_LOCK.json")
OUT = os.path.join(ROOT, "reports", "p0_audit_20260831")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

# 1. 锁定 JSON（目标/种子/哈希）
lock = json.load(open(LOCK, encoding="utf-8"))
seeds = lock["seeds"]
pred_hash = lock["prediction_sha256"]
target_hashes = {t["target_group"] + "/" + t["target_dataset"]: t["feature_sha256"] for t in lock["targets"]}

# 2. run_diagnostics.csv（原始逐种子记录）
diag = {}
with open(os.path.join(CARR, "results", "external_15x10", "run_diagnostics.csv"), encoding="utf-8") as f:
    for row in csv.DictReader(f):
        key = (row["target_group"], row["target_dataset"], int(row["split_seed"]))
        diag[key] = row

assert len(diag) == 150, len(diag)

# 3. 重建逐种子 manifest
records = []
for (group, dataset, seed), d in sorted(diag.items()):
    records.append({
        "target_group": group,
        "target_dataset": dataset,
        "split_seed": seed,
        "record_origin": "reconstructed_from_retained_logs",
        "reconstruction_script": "src/rebuild_panel_e_seed_manifest_20260831.py",
        "reconstruction_script_hash": None,  # 脚本自身哈希，脚本运行后回填
        "input_artifacts": {
            "run_diagnostics": os.path.join(CARR, "results", "external_15x10", "run_diagnostics.csv"),
            "lock_json": LOCK,
        },
        "evidence": {
            "external_labels_used_before_decision": d["external_labels_used_before_decision"],
            "evaluation_rows": int(d["evaluation_rows"]),
            "anchor_positive_count": int(d["anchor_positive_count"]),
            "selected_set_change_fraction": float(d["selected_set_change_fraction"]),
            "mean_relation_uncertainty": float(d["mean_relation_uncertainty"]),
            "prediction_sha256": pred_hash,
            "feature_sha256": target_hashes.get(group + "/" + dataset, "unknown"),
        },
        "auditor": "Hermes（主持人）",
        "cross_check_status": "scheduled",
        "timestamp": "2026-08-31",
    })

manifest_path = os.path.join(OUT, "panel_e_seed_manifest_rebuild.jsonl")
with open(manifest_path, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# 4. 哈希登记（脚本哈希 + 输出哈希；脚本哈希先算自身）
script_hash = sha256_file(os.path.abspath(__file__))
out_hash = sha256_file(manifest_path)
# 回填脚本哈希到记录（重建记录的 evidence 完整性）
for r in records:
    r["reconstruction_script_hash"] = script_hash
with open(manifest_path, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
out_hash = sha256_file(manifest_path)

with open(os.path.join(OUT, "panel_e_seed_manifest_rebuild.sha256"), "w") as f:
    f.write(f"{script_hash}  rebuild_panel_e_seed_manifest_20260831.py\n")
    f.write(f"{out_hash}  panel_e_seed_manifest_rebuild.jsonl\n")

print(f"逐种子 manifest 重建完成：{len(records)} 行（15 目标 × 10 种子）")
print(f"  script_sha256  : {script_hash[:16]}…")
print(f"  manifest_sha256: {out_hash[:16]}…")
print(f"  -> {manifest_path}")
print(f"  哈希登记 -> {os.path.join(OUT, 'panel_e_seed_manifest_rebuild.sha256')}")
