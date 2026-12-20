# DQN Experiment Summary

Source directory: `results/dqn`

## 1. Held-out Test Performance (mean ± std across seeds)

| Dataset | Metric | DQN | Baseline (No Aug) | Random Masked |
|---|---|---|---|---|
| DIABETES | Macro-F1 | 0.7101 ± 0.0338 | 0.6969 ± 0.0307 | 0.6846 ± 0.0215 |
| DIABETES | Balanced accuracy | 0.7046 ± 0.0341 | 0.6891 ± 0.0289 | 0.6769 ± 0.0194 |
| DIABETES | G-mean | 0.6910 ± 0.0387 | 0.6679 ± 0.0313 | 0.6522 ± 0.0183 |
| DIABETES | AUC-PR | 0.6792 ± 0.0430 | 0.6922 ± 0.0596 | 0.6916 ± 0.0621 |
| WDBC | Macro-F1 | 0.9751 ± 0.0216 | 0.9581 ± 0.0196 | 0.9581 ± 0.0196 |
| WDBC | Balanced accuracy | 0.9751 ± 0.0218 | 0.9543 ± 0.0226 | 0.9543 ± 0.0226 |
| WDBC | G-mean | 0.9750 ± 0.0219 | 0.9536 ± 0.0233 | 0.9536 ± 0.0233 |
| WDBC | AUC-PR | 0.9884 ± 0.0156 | 0.9886 ± 0.0144 | 0.9889 ± 0.0148 |

## 2. Learning Evidence During Training (First 10% vs Last 10% Episodes)

| Dataset | Policy | First 10% Return | Last 10% Return | Improvement |
|---|---|---|---|---|
| DIABETES | DQN | -0.0824 | -0.0330 | +0.0495 |
| DIABETES | Random | -0.0783 | -0.0758 | +0.0025 |
| WDBC | DQN | -0.0122 | -0.0101 | +0.0021 |
| WDBC | Random | -0.0138 | -0.0132 | +0.0006 |

## 3. Agent Behaviour & Action Breakdown

| Dataset | Selected Features | Synthetic Samples | Avg Ep. Length | Train Time (s) |
|---|---|---|---|---|
| DIABETES | 6.7 / 8 | 87.7 | 7.66 | 1016.8 |
| WDBC | 28.0 / 30 | 50.7 | 7.78 | 873.5 |

Action distribution over training logs:

- **DIABETES** (6891 steps): Feature drops=4249, restores=1945, noop=697; Augmentation={'SMOTE': 1345, 'ADASYN': 1381, 'ROS': 1422, 'Gaussian': 1375, 'noop': 1368}
- **WDBC** (7006 steps): Feature drops=5519, restores=1308, noop=179; Augmentation={'SMOTE': 1099, 'ADASYN': 2112, 'ROS': 1287, 'Gaussian': 1147, 'noop': 1361}

## 4. Vanilla DQN Ablation (Seed 42)

| Dataset | Variant | Val Macro-F1 | Test Macro-F1 | Selected Features | Synthetic Samples |
|---|---|---|---|---|---|
| DIABETES | Double DQN (default) | 0.7579 | 0.7489 | 5 / 8 | 163 |
| DIABETES | Vanilla DQN | 0.7618 | 0.7057 | 8 / 8 | 9 |
| WDBC | Double DQN (default) | 0.9749 | 1.0000 | 29 / 30 | 102 |
| WDBC | Vanilla DQN | 0.9874 | 0.9875 | 29 / 30 | 87 |
