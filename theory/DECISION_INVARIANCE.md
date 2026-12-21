# DART-HDP: Decision Safety and Rank-Transfer Theory

## 1. Construction

Let `q_i` be an anchor score, `t_i` a heterogeneous-transfer score, and
`a_i = 1[q_i >= tau]` the anchor decision at threshold `tau = 0.5`. Within each
anchor block `B_b = {i: a_i = b}`, DART computes percentile ranks
`r_q(i)` and `r_t(i)` and forms

```text
r_w(i) = (1 - w) r_q(i) + w r_t(i),  0 <= w <= 1.
```

Only the order induced by `r_w` is needed. DART maps that order into two
disjoint score intervals:

```text
B_0 -> [0, tau - epsilon]
B_1 -> [tau + epsilon, 1].
```

The registered implementation uses `epsilon = 0.001` and `w = 0.75`.

## 2. Exact Decision-Invariance Theorem

For every module `i`, DART satisfies

```text
s_i < tau  iff  a_i = 0,
s_i > tau  iff  a_i = 1.
```

Therefore `1[s_i >= tau] = a_i` for every target, source ranker, and transfer
quality. For any fixed target-label vector, TP, TN, FP, and FN are identical to
those of the anchor. Every metric that is a deterministic function of the
confusion matrix, including BAcc, ACC, MCC, F1, G-Mean, Pd, Pf, precision, and
recall, is exactly unchanged.

This guarantee is deterministic. It does not assume that the transfer ranker
is accurate, calibrated, or drawn from the same feature space as the anchor.

## 3. AUC Decomposition

Let `TP`, `TN`, `FP`, and `FN` also denote the corresponding module sets under
the anchor partition. Let `C(U,V;s)` be the number of correctly ordered
positive-negative pairs between sets `U` and `V` under score `s`, with a tie
contributing `0.5`. Because every score in `B_1` is greater than every score in
`B_0`,

```text
AUC(s) = [|TP||TN| + C(TP, FP; s) + C(FN, TN; s)] / (|P||N|).
```

The `TP x TN` cross-block pairs are always correct. The `FN x FP` cross-block
pairs are always incorrect. DART can change only the two within-block terms:

- `TP` versus `FP` inside the anchor-positive block;
- `FN` versus `TN` inside the anchor-negative block.

Thus DART does not obtain AUC gains by moving modules across the decision
boundary. It uses transfer evidence only to resolve the anchor's error-sensitive
ordering inside each fixed decision block.

## 4. Rank-Barycenter Interpretation

For one anchor block, consider the squared-rank objective

```text
min_r (1 - w) ||r - r_q||_2^2 + w ||r - r_t||_2^2.
```

Its unconstrained minimizer is

```text
r* = (1 - w) r_q + w r_t.
```

DART uses the order induced by this weighted rank barycenter and then projects
it into the block's decision-safe score interval. The final blockwise rank
normalization is monotone, so it leaves the barycenter ordering unchanged.

## 5. Monotone-Scale Invariance

Because DART consumes percentile ranks, replacing `q` or `t` with any strictly
increasing transformation leaves the DART order unchanged. This property is
important in HDP, where target-only and heterogeneous-transfer branches often
produce scores on incompatible calibration scales.

## 6. Scope of the Guarantee

The theorem guarantees hard-decision safety, not universal ranking improvement.
A poor transfer ranker can worsen the two within-block terms. The empirical
claim therefore requires paired AUC, AUC-PR, top-k, family-breadth, and external
validation. DICE-HDP is the primary transfer instantiation; the strict TG-TBTS
experiment tests whether the operator generalizes to a different ranker.
