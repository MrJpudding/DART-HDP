# DART-CPDP Comparison

- Scope: all available 68 target datasets.
- Protocol: same-family source selection using target-train features only; target labels are hidden until final scoring.
- Anchor: PTT-Consensus target-only score.
- Transfer branches: six existing CPDP Python ports.
- DART: blockwise rank transfer with weight 0.75; hard anchor partition is invariant.

## Summary

| method          | fusion          |   balanced_accuracy |   accuracy |      auc |   auc_pr |       f1 |      mcc |   recall_pd |       pf |    gmean |      d2h |
|:----------------|:----------------|--------------------:|-----------:|---------:|---------:|---------:|---------:|------------:|---------:|---------:|---------:|
| DART-CPDP-eCPDP | dart_block_rank |            0.652403 |   0.643891 | 0.713201 | 0.499214 | 0.439915 | 0.240924 |    0.606790 | 0.301983 | 0.641629 | 0.365059 |
| PTT-Consensus   | anchor          |            0.652403 |   0.643891 | 0.708844 | 0.489322 | 0.439915 | 0.240924 |    0.606790 | 0.301983 | 0.641629 | 0.365059 |
| eCPDP           | cpdp_transfer   |            0.623913 |   0.648913 | 0.692681 | 0.482371 | 0.402239 | 0.216059 |    0.519399 | 0.271573 | 0.579515 | 0.425939 |

## Paired comparisons

| method          | baseline      | metric            |   mean_delta_dart_vs_cpdp |   wins |   ties |   losses |
|:----------------|:--------------|:------------------|--------------------------:|-------:|-------:|---------:|
| DART-CPDP-eCPDP | eCPDP         | balanced_accuracy |                  0.028490 |    436 |      6 |      238 |
| DART-CPDP-eCPDP | eCPDP         | auc               |                  0.020520 |    436 |      6 |      238 |
| DART-CPDP-eCPDP | eCPDP         | auc_pr            |                  0.016844 |    483 |      4 |      193 |
| DART-CPDP-eCPDP | eCPDP         | mcc               |                  0.024864 |    395 |      5 |      280 |
| DART-CPDP-eCPDP | eCPDP         | gmean             |                  0.062114 |    489 |      5 |      186 |
| DART-CPDP-eCPDP | eCPDP         | d2h               |                 -0.060880 |    173 |      5 |      502 |
| DART-CPDP-eCPDP | PTT-Consensus | auc_pr_vs_anchor  |                  0.009893 |    390 |      1 |      289 |
