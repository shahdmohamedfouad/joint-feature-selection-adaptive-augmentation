## Single-agent vs. two-agent ablation

Mode: full. Episodes: [150].

### diabetes

| algorithm | n_seeds | test_macro_f1 | test_balanced_accuracy | test_g_mean | test_auc_pr | selected_features | synthetic_samples |
|---|---|---|---|---|---|---|---|
| aug_only | 1 | 0.7181 ± 0.0000 | 0.7083 ± 0.0000 | 0.6872 ± 0.0000 | 0.7211 ± 0.0000 | 8.0000 ± 0.0000 | 63.0000 ± 0.0000 |
| fs_only | 1 | 0.7057 ± 0.0000 | 0.6961 ± 0.0000 | 0.6714 ± 0.0000 | 0.7177 ± 0.0000 | 8.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| mappo | 5 | 0.7229 ± 0.0575 | 0.7193 ± 0.0535 | 0.7112 ± 0.0526 | 0.7123 ± 0.0750 | 7.6000 ± 0.5477 | 111.4000 ± 57.9940 |
| ppo | 3 | 0.6917 ± 0.0156 | 0.6846 ± 0.0137 | 0.6645 ± 0.0119 | 0.6842 ± 0.0589 | 7.6667 ± 0.5774 | 25.0000 ± 35.7911 |
| single | 1 | 0.7057 ± 0.0000 | 0.6961 ± 0.0000 | 0.6714 ± 0.0000 | 0.7177 ± 0.0000 | 8.0000 ± 0.0000 | 0.0000 ± 0.0000 |

![diabetes](ablation_diabetes.png)

### Paired differences (test Macro-F1, per seed)

| dataset | comparison | mean_diff | seeds | wins | ties | losses |
|---|---|---|---|---|---|---|
| diabetes | mappo - aug_only | 0.0041 | 1 | 1 | 0 | 0 |
| diabetes | mappo - fs_only | 0.0165 | 1 | 1 | 0 | 0 |
| diabetes | mappo - ppo | 0.0008 | 3 | 2 | 0 | 1 |
| diabetes | mappo - single | 0.0165 | 1 | 1 | 0 | 0 |
| diabetes | ppo - aug_only | -0.0123 | 1 | 0 | 0 | 1 |
| diabetes | ppo - fs_only | 0.0000 | 1 | 0 | 1 | 0 |
| diabetes | ppo - single | 0.0000 | 1 | 0 | 1 | 0 |

With 3 seeds a two-sided Wilcoxon test cannot go below p = 0.25, so no significance is claimed.
