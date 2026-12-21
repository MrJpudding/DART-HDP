# DART-HDP CCF-A Completion Protocol

**Frozen:** 2026-08-05, before generating the new direct-baseline and strict
label-free completion results.

## Claims under test

1. DART preserves every anchor hard prediction while retaining most of the
   ranking utility supplied by DICE.
2. The registered `w=0.75` operator provides value beyond simpler constrained
   reranking rules.
3. The result survives a target partition that is formed without labels,
   product-line clustered inference, and effort-aware evaluation.

## Frozen scope

- Primary targets: 68.
- Seeds: `11, 23, 37, 42, 53, 67, 79, 89, 101, 113`.
- Registered DART weight: `0.75`.
- Decision threshold: `0.5`.
- Target labels may be read only after scores and predictions are fixed.
- Primary ranking metrics: AUC and AUC-PR.
- Primary hard metrics: BAcc and MCC.
- Operational metrics: NDCG, IFA, P/R at 10% and 20%, plus LOC-based metrics
  when a defensible effort column exists.

## Direct systems

- `anchor`: OPT-HDP score and decision.
- `dice_only`: original DICE score and DICE threshold decision.
- `block_anchor_w000`: anchor ordering projected into fixed decision blocks.
- `block_rank_avg_w050`: equal-weight within-block rank average; this is also
  the Borda-equivalent two-ranker baseline.
- `dart_w075`: registered DART.
- `block_dice_w100`: DICE ordering inside fixed anchor blocks.
- `global_rank_w050`: unconstrained global equal-weight rank fusion.
- `global_rank_w075`: unconstrained global rank fusion using the DART weight.

No duplicate Borda implementation is added because, with two complete rankings,
equal-weight Borda and equal-weight rank averaging induce the same ordering.

## Frozen decision gates

1. DART hard predictions equal the anchor for every module.
2. DART mean AUC and AUC-PR exceed the anchor.
3. Relative to DICE-only, DART loses no more than `0.003` AUC and `0.005`
   AUC-PR on average.
4. Relative to `block_rank_avg_w050`, DART improves the sum of mean AUC and
   AUC-PR by at least `0.002`, or significantly improves one primary metric
   without lowering the other by more than `0.002`.
5. Product-line clustered AUC-PR confidence interval has a positive lower bound.
6. At least one LOC-based effort metric improves with statistical support, when
   LOC is available for enough targets.
7. The strict label-free pilot preserves predictions and has positive mean AUC
   and AUC-PR deltas versus its strict anchor.

Failure narrows or rejects the DART novelty claim. It does not permit changing
the registered weight, target list, seed list, or thresholds.

