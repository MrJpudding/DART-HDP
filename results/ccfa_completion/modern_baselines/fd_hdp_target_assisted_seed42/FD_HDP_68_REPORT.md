# FD-HDP 68-Target Supplementary Baseline

## Protocol

- Method: `FD_HDP_py_port_seed42`.
- Scope: 68 targets in `data_ccfa_scope/normalized`.
- Split: stratified 20% labeled target training and 80% target testing, seed 42.
- Sources: nearest same-family source candidates, top 3, ensembled by mean probability.
- Note: this is a local Python-port runner for the public FD-HDP code, not an official 68-target batch script.

## Summary

| method                |   runs |   balanced_accuracy |   accuracy |      auc |   auc_pr |      f1 |      mcc |   recall_pd |       pf |   gmean |      d2h |   failures |
|:----------------------|-------:|--------------------:|-----------:|---------:|---------:|--------:|---------:|------------:|---------:|--------:|---------:|-----------:|
| FD_HDP_py_port_seed42 |     68 |            0.559653 |   0.521537 | 0.675674 | 0.477146 | 0.44364 | 0.120551 |    0.768855 | 0.649549 | 0.26385 | 0.579453 |          0 |

## Failures

No failures.
