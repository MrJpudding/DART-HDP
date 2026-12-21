# Modern HDP Baseline Source Audit

**Audit date:** 2026-08-06  
**Scope:** GitHub repository search, authenticated GitHub code search,
MathWorks File Exchange, publisher pages, author profiles, local artifacts,
and recoverable Git history.  
**Protected directory:** `C:\Users\11745\Desktop\project7` was read only.

## Decision Table

| Method | Canonical DOI | Public artifact found | License | Label-access / protocol status | Decision |
|---|---|---|---|---|---|
| MVSE | `10.1109/QRS.2019.00015` | No implementation found | N/A | Paper-only effort-aware HDP method | Do not fabricate a rerun |
| DTRMM | `10.1109/TSE.2022.3173678` | Deleted author repository recovered from commit `5ca69a2689e9b02bf4737eb811b42497b906b6ab` | None declared | Five hard-coded Python scripts; target labels and target-wide SMOTE are used | Sanity-check only; not a strict label-free baseline |
| JIFA | `10.1109/TR.2023.3305356` | No implementation found | N/A | Paper and bibliographic records only | Do not fabricate a rerun |
| MNAFM | `10.1007/s10515-024-00480-7` | No implementation found | N/A | Publisher states that data are available on request; no code artifact is linked | Do not fabricate a rerun |
| FD-HDP | `10.1145/3742474` | `shiyanshi-yu/FD-HDP`, local snapshot `70a012f...` | None declared | Public workflow uses labeled target data for fine-tuning and alpha selection | Keep as target-assisted supplementary comparison |

## GitHub Evidence

### DTRMM

The first author's repository `PravasranjanBal/TSE` currently has an empty
working tree. Its six commits show that five files were uploaded on
2022-02-12 and deleted one by one on 2022-06-17:

- `hdp_dtc.py`
- `hdp_knn.py`
- `hdp_lr.py`
- `hdp_nb.py`
- `hdp_rf.py`

The pre-deletion snapshot is stored under
`upstream/DTRMM-author-TSE-5ca69a2/`. The snapshot is retained for private
audit only because the repository declares no software license.

The scripts are not a complete batch artifact. They hard-code one source and
one target path, manually select 28 columns, oversample the full target before
the train/test split, merge labeled target training rows into source training,
and contain no dataset-loop or command-line entry point. They therefore cannot
be represented as an executable 68-target strict HDP package.

### FD-HDP

The official public repository is `shiyanshi-yu/FD-HDP`. The audited local
snapshot corresponds to commit `70a012f50915df6339530bed69266db428acfed0`;
the current upstream head is `7bcc5065291e76282c43c0587779fa4e58141712`.
No license file is declared.

The public workflow explicitly creates `X_target_labeled` and
`y_target_labeled`, fine-tunes on those labels, and selects `alpha_T` using
target-label folds. The completed local 68-target seed-42 port is therefore a
target-assisted comparison, not a strict target-label-free baseline.

### MVSE, JIFA, and MNAFM

Exact-title and acronym searches returned only bibliographic indexes,
publication pages, or unrelated acronym matches. Authenticated GitHub code
search found no implementation file for these methods. Repository search and
author-profile enumeration also produced no method repository.

## MATLAB File Exchange Evidence

- `MVSE`: no matching package; the site suggested the unrelated term `MMSE`.
- `DTRMM`: only an unrelated BLAS routine named `dtrmm` was returned.
- `JIFA`: no matching package; the site suggested the unrelated term `JIFS`.
- `MNAFM`: no result.
- `FD-HDP`: only unrelated substring matches.

## Consequence for the TSE Study

Only FD-HDP is presently executable at dataset scale, and it must remain in a
separate target-assisted table. DTRMM has enough recovered material for a
single-pair behavior check but not for a defensible strict 68-target rerun.
MVSE, JIFA, and MNAFM require author-provided code/predictions or a separately
registered clean-room reproduction before they can enter a same-protocol
ranking.

No paper-reported value will be mixed into the frozen DART-HDP statistical
table.

