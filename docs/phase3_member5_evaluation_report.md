# Phase 3 – Member 5 Evaluation Report

## 1. Introduction
This report presents the extended dataset preparation, reward review, reinforcement learning algorithm comparison, ablation experiments, and evaluation results completed for Phase 3.

## 2. Extended Dataset Preparation
Two additional datasets were prepared:
- Credit Card Fraud: binary classification dataset.
- Dry Bean: multiclass classification dataset.

Both datasets were preprocessed, split, and analyzed for class imbalance. The experiments also include the previously used WDBC and Diabetes datasets.

Supporting files:
- `results/phase3_analysis/class_distribution.png`
- `results/phase3_analysis/imbalance_per_class.csv`
- `results/phase3_analysis/imbalance_summary.csv`
- `results/phase3_analysis/imbalance_report.json`

## 3. Reward Configuration Review
The reward weights were reviewed and retained:

| Component | Weight |
|---|---:|
| Feature penalty | 0.001 |
| Sample penalty | 0.001 |
| Redundancy penalty | 0.001 |
| Time penalty | 0.0 |
| Time scale | 1.0 |

No reward-weight changes were considered necessary based on the available review.

## 4. DQN, QMIX and Baseline Comparison
DQN, QMIX, and the baseline were evaluated on four datasets using three seeds (42, 43, and 44).

The following table reports test Macro-F1 as mean ± standard deviation.

| Dataset | Baseline | DQN Tuned | QMIX |
|---|---:|---:|---:|
| Credit Card | 0.9333 ± 0.0162 | 0.9307 ± 0.0193 | 0.9322 ± 0.0170 |
| Diabetes | 0.6969 ± 0.0307 | 0.7018 ± 0.0594 | 0.6795 ± 0.0230 |
| Dry Bean | 0.9338 ± 0.0038 | 0.9325 ± 0.0036 | 0.9333 ± 0.0047 |
| WDBC | 0.9581 ± 0.0196 | 0.9666 ± 0.0192 | 0.9626 ± 0.0250 |

### Interpretation
- DQN achieved the highest mean Macro-F1 on Diabetes and WDBC.
- The baseline achieved the highest mean on Credit Card and Dry Bean.
- QMIX did not consistently outperform DQN or the baseline.
- The Friedman test did not find a statistically significant difference among the compared methods (p = 0.8623).

These findings should be interpreted cautiously because only three seeds were used.

Detailed results are available in:
- `results/phase3_dqn_qmix/summary.md`
- `results/phase3_dqn_qmix/summary_table.csv`

## 5. Additional Evaluation Metrics
The comparison outputs also include:
- Balanced Accuracy
- G-Mean
- AUC-PR

These metrics provide additional information about classification performance, particularly for imbalanced datasets. Their detailed means and standard deviations are stored in `results/phase3_dqn_qmix/summary_table.csv`.

## 6. Ablation Study: XAI vs No-XAI
The ablation experiments compared DQN and QMIX with their No-XAI variants.

Macro-F1 difference (XAI minus No-XAI):

| Dataset | DQN | QMIX |
|---|---:|---:|
| Credit Card | -0.0029 | -0.0022 |
| Diabetes | +0.0157 | -0.0359 |
| Dry Bean | -0.0027 | -0.0012 |
| WDBC | +0.0088 | +0.0003 |

### Interpretation
The effect of XAI-related state information varied across datasets and algorithms. It did not consistently improve Macro-F1 in every experiment.

Detailed results are available in `results/phase3_dqn_qmix/ablation_noxai_summary.csv`.

## 7. PPO and MAPPO Comparison
Existing PPO and MAPPO results were available for WDBC and Diabetes only.

| Dataset | Algorithm | Seeds | Macro-F1 Mean ± Std |
|---|---|---:|---:|
| WDBC | PPO | 2 | 0.9813 ± 0.0087 |
| WDBC | MAPPO | 2 | 0.9688 ± 0.0084 |
| Diabetes | PPO | 2 | 0.7002 ± 0.0079 |
| Diabetes | MAPPO | 1 | 0.7222 ± N/A |

PPO achieved a higher mean Macro-F1 than MAPPO on WDBC. The available MAPPO Diabetes result was higher than the PPO mean, but it came from a single seed, so a reliable multi-seed comparison is not possible.

No PPO or MAPPO results were available for Credit Card or Dry Bean.

## 8. Limitations
- PPO and MAPPO were not evaluated on Credit Card and Dry Bean.
- MAPPO on Diabetes has only one available seed.
- The DQN/QMIX statistical comparison used three seeds and did not show a significant difference.
- Some PPO/MAPPO experiment modes produced identical scores; these results should not be treated as independent evidence of superiority.
- This report summarizes existing experiment outputs; no additional training was performed.

## 9. Conclusion
Phase 3 extended the evaluation to Credit Card Fraud and Dry Bean, reviewed the reward configuration, compared DQN and QMIX against the baseline across four datasets, and examined the effect of removing XAI-related information.

The results indicate that performance depends on the dataset and that XAI-related state information does not provide a universal improvement in Macro-F1. Existing PPO and MAPPO experiments provide an additional comparison on WDBC and Diabetes, subject to the limitations described above.

All conclusions are based on available experimental results, without claiming results for experiments that were not performed.
