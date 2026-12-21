# DART-HDP Strict Label-Free Validation Protocol

**Frozen:** 2026-08-05, before strict-validation results were generated.

## Purpose

The historical 70/30 protocol used a label-stratified target partition. This
validation removes that dependency and tests whether DART-HDP still improves
ranking utility when the target partition and source selection are fully
label-free.

## Frozen Method

- DART weight: `0.75`.
- Anchor: historical OOD-gated PTT formulation.
- Transfer rank view: DICE-HDP score.
- DART may reorder modules only inside the anchor-negative and anchor-positive
  blocks.
- No parameter may be changed after observing strict-validation results.

## Label-Free Target Protocol

1. Split target row identifiers with `train_test_split`, `test_size=0.3`,
   `shuffle=True`, and the frozen seed. Labels are not passed to the splitter.
2. Select the three source projects from target-train features only.
3. Fit every target-side reference, threshold, and representation from target
   features only.
4. Source labels are permitted; target labels are attached only after anchor,
   DICE, and DART scores are fixed.
5. Record row identifiers and verify exact prediction-vector invariance.

## Pilot Gate

Run all 68 targets at seed `42`. Continue to ten seeds only if:

1. mean DART-minus-anchor AUC is greater than zero;
2. mean DART-minus-anchor AUC-PR is greater than zero;
3. all DART hard predictions equal anchor hard predictions;
4. all 68 targets complete without missing or duplicate row identifiers.

## Full 68 x 10 Gate

Seeds: `11, 23, 37, 42, 53, 67, 79, 89, 101, 113`.

The strict validation succeeds only if:

1. mean AUC gain is at least `0.003`;
2. mean AUC-PR gain is at least `0.008`;
3. at least 55% of targets are non-decreasing on each ranking metric;
4. at least four of five dataset families are non-decreasing on both metrics;
5. Holm-adjusted one-sided Wilcoxon p-values are below `0.05` and both
   project-level bootstrap confidence intervals exclude zero;
6. the hard prediction vector, BAcc, and MCC are invariant to `1e-12`;
7. coverage is exactly 68 targets x 10 seeds and all row identifiers are
   unique within target-seed.

Failure of the pilot or full gate does not invalidate the mathematical DART
invariant. It blocks the stronger empirical claim that the observed ranking
gain survives a fully label-free target partition.
