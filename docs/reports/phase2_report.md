# Phase 2 – Data Preparation, Reward Design, and Evaluation
## Member 5 Report

## 1. Overview

This report documents Member 5's contributions to the Joint Feature Selection and Adaptive Data Augmentation using Multi-Agent Reinforcement Learning and Explainable AI project.

The work covers dataset preparation, preprocessing, class-imbalance analysis, shared reward design, evaluation metrics, and the comparison of DQN and PPO against the no-augmentation baseline.

## 2. Dataset Preparation and Data Pipeline

Two datasets were prepared and used in the Phase 2 experiments:

| Dataset | Samples | Features | Class Distribution |
|---|---:|---:|---|
| Breast Cancer Wisconsin (WDBC) | 569 | 30 | 357 / 212 |
| Pima Indians Diabetes | 768 | 8 | 500 / 268 |

The preprocessing pipeline included:

- Data loading and validation.
- Duplicate handling and data cleaning.
- Missing-value handling, including treating zero values in selected Pima medical measurements as missing.
- Median imputation fitted on the training data.
- Feature scaling fitted on the training data.
- Stratified train/validation/test splitting.

The datasets were split using a 70% training, 15% validation, and 15% test ratio, preserving class proportions across splits.

Preprocessing parameters were fitted using training data to avoid information leakage into validation and test sets.

## 3. Shared Reward Function and Redundancy Penalty

A shared reward function was implemented to evaluate the agents' decisions during feature selection and adaptive data augmentation.

The reward design considers:

- Improvement in validation Macro-F1.
- Feature-selection cost.
- Sample or augmentation cost.
- Feature redundancy penalty.

The final reward mode uses the change in Macro-F1 together with penalties for feature usage, sample usage, and redundancy.

The configured penalty weights are:

| Component | Weight |
|---|---:|
| Feature penalty | 0.001 |
| Sample penalty | 0.001 |
| Redundancy penalty | 0.001 |
| Time penalty | 0.0 |

This design encourages the agents to improve predictive performance while considering feature efficiency, augmentation cost, and redundancy.

## 4. Evaluation Methodology

DQN and PPO were evaluated on both datasets using three shared random seeds: 42, 43, and 44.

The no-augmentation baseline metrics were taken from the corresponding per-run results, ensuring comparison on the same held-out test split.

The following evaluation metrics were used:

- **Macro-F1:** Measures classification performance across classes.
- **Balanced Accuracy:** Computes average recall across classes.
- **G-Mean:** Measures the balance between class-wise performance.
- **AUC-PR:** Evaluates precision-recall performance.
- **Training Time:** Measures the time required for model training.

Results are reported as mean ± sample standard deviation across the three seeds.

## 5. Experimental Results

### 5.1 Pima Diabetes

| Model | Macro-F1 | Balanced Accuracy | G-Mean | AUC-PR |
|---|---:|---:|---:|---:|
| Baseline | 0.6969 ± 0.0307 | 0.6891 ± 0.0289 | 0.6679 ± 0.0313 | 0.6922 ± 0.0596 |
| DQN | **0.7101 ± 0.0338** | **0.7046 ± 0.0341** | **0.6910 ± 0.0387** | 0.6792 ± 0.0430 |
| PPO | 0.7000 ± 0.0480 | 0.6927 ± 0.0451 | 0.6748 ± 0.0469 | 0.6776 ± 0.0734 |

DQN achieved the highest mean Macro-F1, Balanced Accuracy, and G-Mean on the Diabetes dataset. However, the baseline achieved the highest AUC-PR.

### 5.2 Breast Cancer Wisconsin (WDBC)

| Model | Macro-F1 | Balanced Accuracy | G-Mean | AUC-PR |
|---|---:|---:|---:|---:|
| Baseline | 0.9581 ± 0.0196 | 0.9543 ± 0.0226 | 0.9536 ± 0.0233 | 0.9886 ± 0.0144 |
| DQN | **0.9751 ± 0.0216** | **0.9751 ± 0.0218** | **0.9750 ± 0.0219** | 0.9884 ± 0.0156 |
| PPO | 0.9750 ± 0.0125 | 0.9730 ± 0.0126 | 0.9729 ± 0.0127 | **0.9902 ± 0.0131** |

DQN achieved the highest mean Macro-F1, Balanced Accuracy, and G-Mean. PPO achieved the highest AUC-PR.

### 5.3 Training Time Comparison

| Dataset | DQN (seconds) | PPO (seconds) |
|---|---:|---:|
| Diabetes | 1016.76 | 331.98 |
| WDBC | 873.48 | 212.30 |

PPO required less average training time than DQN in both experiments. Training time is considered separately from predictive performance.

## 6. Comparison Tables and Graphs

The generated comparison artifacts are available in `results/phase2_comparison/`.

**Comparison tables:**
- `comparison_by_seed.csv`
- `comparison_summary.csv`

**Comparison graphs:**
- `diabetes_metrics_comparison.png`
- `wdbc_metrics_comparison.png`
- `training_time_comparison.png`

### WDBC Metrics Comparison

![WDBC Metrics Comparison](../../results/phase2_comparison/wdbc_metrics_comparison.png)

### Diabetes Metrics Comparison

![Diabetes Metrics Comparison](../../results/phase2_comparison/diabetes_metrics_comparison.png)

### Training Time Comparison

![Training Time Comparison](../../results/phase2_comparison/training_time_comparison.png)

## 7. Discussion

The experimental results show that both reinforcement learning approaches can improve selected predictive metrics compared with the no-augmentation baseline.

DQN achieved the highest mean Macro-F1 on both datasets, although its advantage over PPO on WDBC was extremely small.

PPO achieved the highest AUC-PR on WDBC, while the baseline achieved the highest AUC-PR on Diabetes.

PPO also demonstrated lower average training time in the reported experiments.

These findings indicate that algorithm performance depends on the dataset and evaluation metric. No single algorithm outperformed all alternatives across every metric.

Since the comparison uses only three seeds, the results should be interpreted as descriptive evidence rather than definitive statistical conclusions.

## 8. Testing and Validation

The relevant evaluation and supporting test modules were executed after synchronizing the latest repository changes.

**Test result: 64 passed.**

This confirms that all tests in the executed test selection passed successfully.

## 9. Conclusion

Member 5 completed the main Phase 2 responsibilities related to dataset preparation, preprocessing, reward design, evaluation, and comparison.

The final deliverables include prepared datasets and preprocessing pipelines, the shared reward function and redundancy penalty, evaluation modules, comparison tables, comparison graphs, and this evaluation report.

The results provide a reproducible comparison of DQN, PPO, and the no-augmentation baseline across the WDBC and Pima Diabetes datasets using three shared random seeds.