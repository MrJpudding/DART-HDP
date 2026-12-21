"""Reuse completed target records without retraining or overwriting archives."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
OLD = Path('C:/Users/11745/Documents/Codex/2026-07-28/outputs-project7-resume-prompt-md/work/tac_tbts_experiment')
FILES = [
    'fd_hdp_68_seed42_weighted/fd_hdp_68_metrics.csv',
    'python_port_alignment_68target_v5_lowmem600/mscpdp_python_port_minimal_metrics.csv',
    'python_port_68_seed42_accepted_ports/mscpdp_python_port_minimal_metrics.csv',
    'ctkcca_additional_port_full68/ctkcca_additional_port_metrics.csv',
    'mjwdel_matlab_fixed_68_seed42/mscpdp_10_method_comparison_metrics.csv',
]
frames, manifest = [], []
for relative in FILES:
    path = OLD/relative
    df = pd.read_csv(path).rename(columns={'family':'target_group','seed':'split_seed','bacc':'balanced_accuracy'})
    df['source_file'] = str(path)
    manifest.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(df)))
    frames.append(df)
all_rows = pd.concat(frames,ignore_index=True)
keys = ['method','target_group','target_dataset','split_seed']
if all_rows.duplicated(keys).any():
    raise ValueError('Overlapping records: select an explicit provenance before combining')
metrics = ['balanced_accuracy','auc','auc_pr','mcc']
success = all_rows.status.eq('ok') & np.isfinite(all_rows[metrics]).all(axis=1)
accepted = all_rows[success].copy()
accepted.to_csv(OUT/'reused_target_results.csv',index=False)
summary=[]
for method,g in all_rows.groupby('method'):
    valid = accepted[accepted.method.eq(method)]
    target_means = valid.groupby(['target_group','target_dataset'])[metrics].mean()
    summary.append(dict(method=method,successful_targets=len(target_means),records=len(valid),
                        seeds=','.join(map(str,sorted(valid.split_seed.unique()))),
                        failed_or_nonfinite=len(g)-len(valid),label_policy=';'.join(g.label_policy.dropna().unique()),
                        **target_means.mean().to_dict()))
summary=pd.DataFrame(summary)
summary.to_csv(OUT/'reuse_coverage_and_means.csv',index=False)
(OUT/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(summary.to_string(index=False))
