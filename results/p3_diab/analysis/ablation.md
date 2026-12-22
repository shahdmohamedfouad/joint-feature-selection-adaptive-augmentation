Status: PARTIAL. This summary covers the currently available diabetes runs only; additional runs and refreshed analysis are still pending.

## Single-agent vs. two-agent ablation

Mode: full. Episodes: [150].

### diabetes

| algorithm | n_seeds | test_macro_f1 | test_balanced_accuracy | test_g_mean | test_auc_pr | selected_features | synthetic_samples |
|---|---|---|---|---|---|---|---|
| aug_only | 1 | 0.7181 ± 0.0000 | 0.7083 ± 0.0000 | 0.6872 ± 0.0000 | 0.7211 ± 0.0000 | 8.0000 ± 0.0000 | 63.0000 ± 0.0000 |
| fs_only | 1 | 0.7057 ± 0.0000 | 0.6961 ± 0.0000 | 0.6714 ± 0.0000 | 0.7177 ± 0.0000 | 8.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| mappo | 1 | 0.7222 ± 0.0000 | 0.7138 ± 0.0000 | 0.6973 ± 0.0000 | 0.7485 ± 0.0000 | 8.0000 ± 0.0000 | 163.0000 ± 0.0000 |
| ppo | 1 | 0.7057 ± 0.0000 | 0.6961 ± 0.0000 | 0.6714 ± 0.0000 | 0.7177 ± 0.0000 | 8.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| single | 1 | 0.7057 ± 0.0000 | 0.6961 ± 0.0000 | 0.6714 ± 0.0000 | 0.7177 ± 0.0000 | 8.0000 ± 0.0000 | 0.0000 ± 0.0000 |

![diabetes](ablation_diabetes.png)

### Paired differences (test Macro-F1, per seed)

| dataset | comparison | mean_diff | seeds | wins | ties | losses |
|---|---|---|---|---|---|---|
| diabetes | mappo - aug_only | 0.0041 | 1 | 1 | 0 | 0 |
| diabetes | mappo - fs_only | 0.0165 | 1 | 1 | 0 | 0 |
| diabetes | mappo - ppo | 0.0165 | 1 | 1 | 0 | 0 |
| diabetes | mappo - single | 0.0165 | 1 | 1 | 0 | 0 |
| diabetes | ppo - aug_only | -0.0123 | 1 | 0 | 0 | 1 |
| diabetes | ppo - fs_only | 0.0000 | 1 | 0 | 1 | 0 |
| diabetes | ppo - single | 0.0000 | 1 | 0 | 1 | 0 |

With 3 seeds a two-sided Wilcoxon test cannot go below p = 0.25, so no significance is claimed.
