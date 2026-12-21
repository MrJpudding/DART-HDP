# DART-HDP Strict TG-TBTS Stress-Test Protocol

**Frozen:** 2026-08-05, before results were generated.

## Claim Under Test

DART is a model-agnostic decision-safe rank-transfer operator rather than a
DICE-specific post-processing rule. This auxiliary experiment instantiates the
transfer rank with TG-TBTS under a fully label-free target partition.

## Frozen Settings

- DART weight: `0.75`; no retuning is permitted.
- Target split: random 70/30 split of row identifiers using the frozen seed;
  labels are not passed to the splitter.
- Source selection: three sources selected from target-train features only.
- Anchor: strict-protocol OOD-gated PTT.
- Transfer rank: strict-protocol TG-TBTS probability.
- Seeds: `11, 23, 37, 42, 53, 67, 79, 89, 101, 113`.
- Scope: all 68 frozen targets.

## Pilot Gate

Seed 42 continues to the full run only if mean AUC and AUC-PR gains are both
positive, the prediction vector is unchanged, and all 68 targets complete.

## Full Gate

1. Mean AUC gain is positive.
2. Mean AUC-PR gain is positive.
3. At least 55% of targets are non-decreasing on each metric.
4. DART and anchor hard predictions are identical for all 680 runs.
5. BAcc and MCC differ by at most `1e-12`.
6. Coverage and row-identifier audits pass.

This stress test does not replace the main DICE instantiation. It tests the
generality of the safety mechanism and the strict label-free protocol.
