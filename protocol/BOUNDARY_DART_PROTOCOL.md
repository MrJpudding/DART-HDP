# Boundary-Localized DART Candidate Protocol

**Frozen:** 2026-08-05, before candidate results were generated.

## Hypothesis

The AUC terms that DART can change involve false positives inside the
anchor-positive block and false negatives inside the anchor-negative block.
Transfer should therefore be concentrated near the anchor decision boundary,
where anchor uncertainty is highest, while optional rank-displacement caps
limit large block-internal moves.

## Candidate Family

Within each anchor block, let `r_a` and `r_t` be anchor and DICE percentile
ranks. Define boundary uncertainty

```text
u_i = r_a(i)       for anchor-negative modules,
u_i = 1-r_a(i)     for anchor-positive modules.
```

For registered `gamma` and displacement cap `c`,

```text
r_cap = r_a + clip(r_t-r_a, -c, c)
beta_i = 0.75 * u_i^gamma
r_i = (1-beta_i)r_a + beta_i r_cap.
```

The induced order is mapped into the same disjoint DART score blocks, so hard
decision invariance remains exact.

Registered candidates, in tie-breaking order:

1. `fixed`: gamma 0, cap 1.00 (current DART)
2. `boundary_sqrt`: gamma 0.5, cap 1.00
3. `boundary_linear`: gamma 1.0, cap 1.00
4. `boundary_square`: gamma 2.0, cap 1.00
5. `trust_half`: gamma 0, cap 0.50
6. `boundary_linear_trust_half`: gamma 1.0, cap 0.50
7. `trust_quarter`: gamma 0, cap 0.25

No candidate or parameter may be added after results are read.

## Selection

- Development scope: frozen 33 targets, seed 42 only.
- Eligible candidates must have nonnegative mean AUC and AUC-PR gains and at
  least three families nonnegative on both metrics.
- Select the eligible candidate maximizing mean AUC gain plus mean AUC-PR
  gain; ties follow the registered order above.

## Confirmation and External Gate

Continue only if the selected candidate is not `fixed` and satisfies:

- 35-target confirmation: AUC gain >= 0.010, AUC-PR gain >= 0.015, and at
  least 26 AUC-PR non-decreasing targets;
- 15-target external panel: AUC gain >= 0.009, AUC-PR gain >= 0.045, and at
  least 14 AUC-PR non-decreasing targets;
- exact hard-prediction invariance on both panels.

## Full Gate

On 68 targets x 10 seeds, the candidate must retain AUC gain >= 0.007 and
AUC-PR gain >= 0.016, must not increase the loss count for either metric over
the current DART result, and must reduce at least one loss count. Otherwise the
enhancement is rejected and current DART is retained.
