# DART-HDP Protocol

**Frozen:** 2026-08-05, before DART-HDP metrics are generated.

## Problem reformulation

HDP supports at least two different decisions:

1. binary classification, evaluated by BAcc, MCC, F1, G-Mean, Pd, and Pf;
2. module prioritization, evaluated by AUC and AUC-PR.

Changing the target decision boundary to improve ranking can cause negative
transfer in every confusion-matrix metric. DART-HDP instead asks whether
heterogeneous evidence can improve prioritization under the hard constraint that
the anchor decision partition is unchanged.

## Algorithm

For a target module `i`, let `a_i` be the frozen anchor prediction and let
`h_i` and `d_i` be the empirical target ranks of the anchor and DICE scores.
Within each anchor block separately, compute

```text
r_i(w) = (1-w) * rank_block(h_i) + w * rank_block(d_i).
```

Map the negative block to `[0, 0.5)` and the positive block to `(0.5, 1]`:

```text
s_i = 0.5 * r_i(w)                    when a_i = 0
s_i = 0.5 + 0.5 * r_i(w)              when a_i = 1
```

Use the original anchor prediction as the hard DART prediction. Therefore all
confusion-matrix metrics are exactly invariant. Only within-block ranking can
change.

## Frozen candidate family

`w in {0.25, 0.50, 0.75, 1.00}`.

The 33 development projects select one weight. A weight is eligible when:

- mean AUC delta is nonnegative;
- mean AUC-PR delta is nonnegative;
- at least three of five development families have nonnegative mean AUC delta;
- at least three families have nonnegative mean AUC-PR delta.

Choose the eligible weight maximizing `mean_delta_AUC + mean_delta_AUC_PR`,
then the smaller weight.

## Confirmation gate: 35 targets

The selected weight is evaluated once on all 35 additional PROMISE targets.
It passes when:

1. BAcc and MCC differences are numerically zero;
2. mean AUC delta is at least `+0.003`;
3. mean AUC-PR delta is at least `+0.005`;
4. at least 60% of targets have nonnegative AUC-PR delta;
5. no product line contributes more than 40% of total positive AUC-PR gain.

## External gate: 15 projects x 10 seeds

Only if the 35-target gate passes, apply the frozen weight to the existing locked
15-project external module predictions. External labels must not affect the
weight or score construction.

It passes when:

1. BAcc and MCC remain exactly unchanged;
2. mean AUC delta is at least `+0.003`;
3. mean AUC-PR delta is at least `+0.010`;
4. at least eight projects have nonnegative AUC-PR delta;
5. no one project contributes more than 35% of total positive AUC-PR gain;
6. row IDs, label joins, hashes, and repeated-run determinism pass.

If the external gate fails, DART-HDP stops. No weight adjustment is permitted.

## Eligible claims

- exact preservation of the anchor hard-decision confusion matrix;
- extraction of heterogeneous ranking information under a decision-safety
  constraint;
- monotone recalibration invariance because only empirical ranks are transferred;
- empirical AUC/AUC-PR improvement if the frozen gates pass.

DART-HDP does not claim improved BAcc or per-target ranking improvement.

