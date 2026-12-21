# Product-Line Exclusion and Safe-Opportunity Analysis

## Source audit

- Release-only protocol: 676 of 2040 selected source rows came from the target product line; 373 of 680 target-seed pairs used at least one such source.
- Product-line-excluded protocol: 0 same-line source rows across 2040 selections.

## Protocol means

| protocol               |   targets |   runs |   anchor_balanced_accuracy |   anchor_mcc |   anchor_auc |   anchor_auc_pr |   dart_balanced_accuracy |   dart_mcc |   dart_auc |   dart_auc_pr |   delta_auc |   delta_auc_pr |
|:-----------------------|----------:|-------:|---------------------------:|-------------:|-------------:|----------------:|-------------------------:|-----------:|-----------:|--------------:|------------:|---------------:|
| release_only_exclusion |        68 |    680 |                   0.657734 |     0.248597 |     0.720845 |        0.505800 |                 0.657734 |   0.248597 |   0.726526 |      0.518956 |    0.005681 |       0.013156 |
| product_line_exclusion |        68 |    680 |                   0.656741 |     0.247605 |     0.717233 |        0.499261 |                 0.656741 |   0.247605 |   0.723181 |      0.513909 |    0.005948 |       0.014647 |

## Product-line-excluded DART versus anchor

```json
{
  "auc": {
    "bootstrap_ci": [
      0.0003594798860293095,
      0.011619290605113715
    ],
    "losses": 25,
    "mean": 0.0059478174146452845,
    "median": 0.0062349901698381454,
    "ties": 0,
    "wilcoxon_p_two_sided": 0.016887487945743893,
    "wins": 43
  },
  "auc_pr": {
    "bootstrap_ci": [
      0.005413851301772084,
      0.023808901221410828
    ],
    "losses": 19,
    "mean": 0.014647245345705358,
    "median": 0.01193287528822023,
    "ties": 0,
    "wilcoxon_p_two_sided": 0.0003347897556025276,
    "wins": 49
  }
}
```

## Safe opportunity

```json
{
  "mean_captured_auc_gain": 0.0059478174146452845,
  "mean_safe_opportunity": 0.1694364850896741,
  "median_safe_opportunity": 0.1682618328430682,
  "median_target_captured_fraction": 0.021206360765185284,
  "opportunity_weighted_captured_fraction": 0.03510352219297637,
  "targets": 68,
  "targets_with_positive_gain": 43
}
```
