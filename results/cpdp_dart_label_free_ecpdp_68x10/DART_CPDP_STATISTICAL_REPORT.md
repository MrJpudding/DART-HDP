# DART-CPDP Statistical Analysis

- All comparisons are paired by target dataset.
- Bootstrap intervals are exploratory target-level intervals because this run uses one seed.

## Statistical comparisons

| method          | baseline      | metric            |   mean_delta |   ci95_low |   ci95_high |   wins |   ties |   losses |   wilcoxon_p |
|:----------------|:--------------|:------------------|-------------:|-----------:|------------:|-------:|-------:|---------:|-------------:|
| DART-CPDP-eCPDP | PTT-Consensus | balanced_accuracy |     0.000000 |   0.000000 |    0.000000 |      0 |     68 |        0 |     1.000000 |
| DART-CPDP-eCPDP | PTT-Consensus | auc               |     0.004356 |  -0.002214 |    0.010796 |     42 |      0 |       26 |     0.090538 |
| DART-CPDP-eCPDP | PTT-Consensus | auc_pr            |     0.009893 |   0.000711 |    0.019325 |     42 |      0 |       26 |     0.032965 |
| DART-CPDP-eCPDP | PTT-Consensus | mcc               |     0.000000 |   0.000000 |    0.000000 |      0 |     68 |        0 |     1.000000 |
| DART-CPDP-eCPDP | PTT-Consensus | gmean             |     0.000000 |   0.000000 |    0.000000 |      0 |     68 |        0 |     1.000000 |
| DART-CPDP-eCPDP | PTT-Consensus | d2h               |     0.000000 |   0.000000 |    0.000000 |      0 |     68 |        0 |     1.000000 |
| DART-CPDP-eCPDP | eCPDP         | balanced_accuracy |     0.028490 |   0.015980 |    0.041177 |     47 |      0 |       21 |     0.000015 |
| DART-CPDP-eCPDP | eCPDP         | auc               |     0.020520 |   0.010728 |    0.031330 |     47 |      0 |       21 |     0.000014 |
| DART-CPDP-eCPDP | eCPDP         | auc_pr            |     0.016844 |   0.011268 |    0.023064 |     56 |      0 |       12 |     0.000000 |
| DART-CPDP-eCPDP | eCPDP         | mcc               |     0.024864 |   0.004437 |    0.046260 |     40 |      0 |       28 |     0.023770 |
| DART-CPDP-eCPDP | eCPDP         | gmean             |     0.062114 |   0.041768 |    0.083264 |     56 |      0 |       12 |     0.000000 |
| DART-CPDP-eCPDP | eCPDP         | d2h               |    -0.060880 |  -0.079734 |   -0.042251 |     12 |      0 |       56 |     0.000000 |

## Product-family deltas against PTT-Consensus

| method          | target_group   |   mean_delta |   wins |   ties |   losses |
|:----------------|:---------------|-------------:|-------:|-------:|---------:|
| DART-CPDP-eCPDP | AEEEM          |    -0.016907 |      2 |      0 |        3 |
| DART-CPDP-eCPDP | NASA           |     0.005948 |      2 |      0 |        3 |
| DART-CPDP-eCPDP | PROMISE        |     0.012080 |     33 |      0 |       17 |
| DART-CPDP-eCPDP | RELINK         |     0.015943 |      1 |      0 |        2 |
| DART-CPDP-eCPDP | SOFTLAB        |     0.015131 |      4 |      0 |        1 |
