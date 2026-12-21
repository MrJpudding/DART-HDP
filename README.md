# DART-HDP: Decision-Anchored Rank Transfer for Heterogeneous Defect Prediction

Official implementation and replication package for:

> **DART-HDP: Decision-Anchored Rank Transfer for Heterogeneous Defect Prediction**  
> Sipeng Zhang and Min Wang  
> *School of Information Engineering, Yangzhou University, Yangzhou, China*

---

## Overview

Heterogeneous defect prediction (HDP) transfers defect knowledge from labeled source projects to a target project with a different metric schema. Standard HDP methods output a single transferred score that simultaneously alters **both** inspection priority ordering and the binary release/testing decisions governed by an established policy.

**DART-HDP** decouples these two deployment utilities:

1. **DART-Anchor** fixes the binary decision partition $a_i = \mathbb{I}[q_i \ge \tau]$ at operating threshold $\tau = 0.5$.
2. **DART-Ranker** supplies target-label-free heterogeneous ordering evidence $t_i$.
3. **DART-Operator** combines the percentile ranks of $q_i$ and $t_i$ **strictly within each predicted class block** $B_0 = \{i : a_i = 0\}$ and $B_1 = \{i : a_i = 1\}$, then projects the refined blockwise orders into disjoint score intervals $[0, \tau - \epsilon]$ and $[\tau + \epsilon, 1]$ ($\epsilon = 0.001$, global weight $w = 0.75$).

### Key Guarantees & Findings

- **Exact Decision Preservation**: Every binary anchor decision and every confusion-matrix metric (Balanced Accuracy, MCC, F1, Recall, Precision, Pf, G-Mean) is deterministically preserved (`0 / 350` confirmation flips; `0 / 680` full-benchmark flips) for any finite auxiliary ranker.
- **Exact AUC Decomposition**: Within-block ranking can improve only $\mathrm{TP}\text{ vs. }\mathrm{FP}$ and $\mathrm{FN}\text{ vs. }\mathrm{TN}$ pairs, while $\mathrm{FN}\text{ vs. }\mathrm{FP}$ ordering errors are structurally irreparable under a fixed partition.
- **Confirmation Panel (35 held-out targets $\times$ 10 seeds)**: Preserves all 350 anchor decision vectors and increases mean AUC by **+0.0056** and mean AUC-PR by **+0.0088** (both 95% target-bootstrap CIs include zero, as transparently reported in the paper).

---

## Quick Start

### 1. Environment Setup

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Run Unit & Contract Tests

```bash
python -m unittest discover -s tests -v
```

### 3. One-Command Reconstruction of Reported Results

Recompute `dart_score` directly from the frozen per-module DART-Anchor and DART-Ranker predictions using the exact DART-Operator equation, verify zero hard-decision flips, and reproduce the headline AUC / AUC-PR / BAcc / MCC summaries:

```bash
python reproduce_results.py
```

### 4. Standalone Usage of `DART-Operator`

```python
import numpy as np
from src.dart_operator import dart_score, auc_decomposition

anchor_score = np.array([0.15, 0.42, 0.61, 0.88])
ranker_score = np.array([0.80, 0.20, 0.90, 0.30])
anchor_pred = (anchor_score >= 0.5).astype(int)

dart_s = dart_score(anchor_score, ranker_score, anchor_pred, weight=0.75)
assert np.array_equal((dart_s >= 0.5).astype(int), anchor_pred)
```

---

## Repository Structure

```text
DART-HDP/
├── reproduce_results.py          # One-command equation-based reconstruction & audit
├── requirements.txt              # Core Python dependencies
├── LICENSE                       # MIT License
├── src/
│   ├── dart_operator.py          # Self-contained DART-Operator & AUC decomposition
│   ├── run_dart.py               # Core DART evaluation pipeline
│   ├── run_dart_strict_label_free.py
│   ├── run_dart_strict_product_line_excluded.py
│   ├── run_dart_strict_ablation.py
│   ├── run_dart_strict_tgtbts.py
│   ├── run_dart_cpdp.py
│   ├── run_strict_external_baselines.py
│   ├── aggregate_*.py            # Panel aggregation & bootstrap inference scripts
│   ├── analyze_*.py              # Effort-aware, ablation, sensitivity, CPDP analyses
│   └── audit_*.py                # Integrity, lineage, and flip-estimand audits
├── tests/
│   ├── test_dart_operator.py     # Self-contained operator & theorem contract tests
│   ├── test_dart.py              # Pipeline & invariant tests
│   ├── test_dart_cpdp.py         # CPDP operator tests
│   └── test_dtrmm_recovered_adapter.py
├── protocol/                     # Preregistration and experimental protocol specs
├── theory/
│   └── DECISION_INVARIANCE.md    # Formal statement of decision invariance & AUC bounds
├── baseline_sources/             # Upstream baseline adapters & provenance audit
├── baseline_expansion_20260906/  # Expanded baseline manifest & reused target summaries
└── results/                      # Frozen predictions, target summaries, and manifests
    ├── ccfa_completion/          # Confirmation 35x10, strict 10-seed, ablations, effort-aware
    ├── dart_full68_10seed/       # Exploratory 68x10 frozen predictions
    ├── boundary_dart_search/     # Frozen 35-target confirmation manifest
    ├── cpdp_dart_label_free_ecpdp_68x10/
    └── strict_tgtbts_seed42/     # Strict TG-TBTS ranker substitution results
```

---

## Datasets & Licensing

Experiments span 68 releases across five public benchmark families (AEEEM, NASA, PROMISE, ReLink, and Softlab). Raw dataset redistribution follows the licenses and access terms of the original repositories; this repository provides the frozen per-module prediction artifacts, target manifests, and reconstruction scripts needed to verify the DART-Operator and all reported aggregate metrics without retraining the neural component.

---

## Citation

If you use this code or artifact in your research, please cite:

```bibtex
@article{zhang2026darthdp,
  title   = {{DART-HDP}: Decision-Anchored Rank Transfer for Heterogeneous Defect Prediction},
  author  = {Zhang, Sipeng and Wang, Min},
  journal = {IEEE Transactions on Software Engineering},
  year    = {2026},
  note    = {Submitted / Under Review}
}
```
