# DART-HDP Full 68-Target Protocol

**Frozen:** 2026-08-05 after the 35-target and external gates passed, before
generating DART scores for the remaining primary-benchmark seeds.

## Frozen method

- Method: DART-HDP.
- Weight: `w = 0.75`.
- Anchor: exact historical hard-gate score and prediction.
- Transfer score: DICE-HDP set/relation fused margin generated independently for
  each target and split seed.
- Negative score block: `[0, 0.499]`.
- Positive score block: `[0.501, 1]`.
- Hard prediction: exact anchor prediction.
- Seeds: `11, 23, 37, 42, 53, 67, 79, 89, 101, 113`.
- Targets: all frozen 68 primary targets.

No weight, score block, target, seed, source selection, or view definition may be
changed after this protocol.

## Required outputs

- run-level metrics for anchor and DART;
- target-level ten-seed means;
- family-level means;
- per-module scores and exact hard predictions;
- AUC and AUC-PR win/tie/loss counts;
- paired Wilcoxon tests with Holm correction;
- target-level bootstrap confidence intervals;
- Cliff's delta;
- exact BAcc/MCC invariance audit;
- row-ID, label-join, source-coverage, file-hash, and deterministic-rerun audits.

## Full-evidence success criteria

1. Mean target-level AUC delta is at least `+0.005`.
2. Mean target-level AUC-PR delta is at least `+0.010`.
3. At least 60% of targets have nonnegative AUC delta.
4. At least 60% of targets have nonnegative AUC-PR delta.
5. At least four of five dataset families have nonnegative mean AUC and AUC-PR
   deltas.
6. BAcc and MCC are exactly invariant for every run.
7. AUC and AUC-PR improvements are statistically supported after Holm correction
   or the confidence intervals and effect sizes clearly justify a narrower claim.
8. All integrity audits pass.

Failure of a significance criterion narrows the claim; it does not permit tuning.

