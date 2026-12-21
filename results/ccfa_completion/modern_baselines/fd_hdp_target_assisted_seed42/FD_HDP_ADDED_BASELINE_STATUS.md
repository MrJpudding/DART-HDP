# FD-HDP Added Baseline Status

## Completion

- `FD_HDP_py_port_seed42` completed 68/68 targets with 0 failures.
- The runner uses the public FD-HDP architecture as a local Python-port batch baseline, not an official 68-target script.
- Protocol: seed 42, 20% labeled target data, 80% target test data, nearest same-family top-3 source ensemble.

## Ranking Among Recently Extended External Baselines

|   bacc_rank | method                |   runs |   balanced_accuracy |      auc |   auc_pr |       f1 |       mcc |   recall_pd |       pf |    gmean |      d2h | note                                                            |
|------------:|:----------------------|-------:|--------------------:|---------:|---------:|---------:|----------:|------------:|---------:|---------:|---------:|:----------------------------------------------------------------|
|           1 | MSMDA_model_py_port   |     68 |            0.656398 | 0.711193 | 0.514346 | 0.46765  | 0.266494  |    0.582322 | 0.269525 | 0.637923 | 0.369353 | Python port supplementary baseline                              |
|           2 | eCPDP_py_port         |     68 |            0.638593 | 0.706041 | 0.49495  | 0.404456 | 0.242843  |    0.47848  | 0.201293 | 0.589291 | 0.416447 | Python port supplementary baseline                              |
|           3 | BFilterNB_py_port     |     68 |            0.618995 | 0.699483 | 0.464321 | 0.358233 | 0.237084  |    0.360332 | 0.122342 | 0.539149 | 0.471163 | Python port supplementary baseline                              |
|           4 | BurakMHD_py_port      |     68 |            0.563578 | 0.585637 | 0.350896 | 0.369532 | 0.10372   |    0.613641 | 0.486485 | 0.482768 | 0.498183 | Python port supplementary baseline                              |
|           5 | FD_HDP_py_port_seed42 |     68 |            0.559653 | 0.675674 | 0.477146 | 0.44364  | 0.120551  |    0.768855 | 0.649549 | 0.26385  | 0.579453 | Local FD-HDP Python-port runner; target-supervised 20pct labels |
|           6 | MJWDEL                |     68 |            0.517369 | 0.581901 | 0.163874 | 0.327912 | 0.0399167 |    0.637706 | 0.602969 | 0.110191 | 0.66677  | Fixed Matlab reference with low-memory repair                   |

## Files

- FD-HDP metrics: `fd_hdp_68_seed42_weighted/fd_hdp_68_metrics.csv`
- FD-HDP summary: `fd_hdp_68_seed42_weighted/fd_hdp_68_summary.csv`
- Combined summary: `fd_hdp_68_seed42_weighted/fd_hdp_with_selected_external_68_summary.csv`
- Runner: `run_fd_hdp_68.py`

## Paper Note

FD-HDP should be reported as a supplementary target-supervised/deep HDP reference because it uses labeled target data during fine-tuning. It should not be mixed into the strictly unsupervised HDP main comparison without this protocol distinction.