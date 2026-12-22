# Phase 2 - DQN and PPO Evaluation

Comparison uses the three shared seeds (42, 43, 44).
Baseline metrics are taken from the per-run no-augmentation baseline
reported alongside DQN/PPO, ensuring the same held-out test split.
Values are mean +/- sample standard deviation across seeds.

## DIABETES

| Model | Macro-F1 | Balanced Accuracy | G-Mean | AUC-PR |
|---||---:||---:||---:||---:|
| Baseline | 0.6969 +/- 0.0307 | 0.6891 +/- 0.0289 | 0.6679 +/- 0.0313 | 0.6922 +/- 0.0596 |
| DQN | 0.7101 +/- 0.0338 | 0.7046 +/- 0.0341 | 0.6910 +/- 0.0387 | 0.6792 +/- 0.0430 |
| PPO | 0.7000 +/- 0.0480 | 0.6927 +/- 0.0451 | 0.6748 +/- 0.0469 | 0.6776 +/- 0.0734 |

| Algorithm | Mean training time (seconds) |
|---|---:|
| DQN | 1016.76 |
| PPO | 331.98 |

## WDBC

| Model | Macro-F1 | Balanced Accuracy | G-Mean | AUC-PR |
|---||---:||---:||---:||---:|
| Baseline | 0.9581 +/- 0.0196 | 0.9543 +/- 0.0226 | 0.9536 +/- 0.0233 | 0.9886 +/- 0.0144 |
| DQN | 0.9751 +/- 0.0216 | 0.9751 +/- 0.0218 | 0.9750 +/- 0.0219 | 0.9884 +/- 0.0156 |
| PPO | 0.9750 +/- 0.0125 | 0.9730 +/- 0.0126 | 0.9729 +/- 0.0127 | 0.9902 +/- 0.0131 |

| Algorithm | Mean training time (seconds) |
|---|---:|
| DQN | 873.48 |
| PPO | 212.30 |

## Interpretation

Results should be interpreted per dataset. A higher score is better for all
four predictive metrics. Training time is reported separately and is not
a measure of predictive quality. With three seeds, conclusions should be
treated as descriptive rather than definitive statistical evidence.
