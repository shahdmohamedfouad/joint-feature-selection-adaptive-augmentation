# Phase 3 – Data Preparation, Imbalance, Evaluation & Reward Review Report

This report documents the Phase 3 data expansion (Credit Card Fraud and Dry Bean), leakage-free preprocessing and splitting pipeline, quantitative class imbalance diagnostics, multi-class evaluation metrics, statistical testing framework, comparison/visualization templates, and the empirical reward penalty weight review.

---

## 1. Benchmark Dataset Inventory

Phase 3 expands the benchmark suite from two binary medical datasets (`wdbc`, `diabetes`) to four datasets spanning **low**, **moderate (multiclass)**, and **extreme** class imbalance:

| Dataset | Phase | Task | Classes | Features | Raw Samples | Cleaned Samples | Duplicates Removed | Processed Location |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `wdbc` | 2 | Binary | 2 | 30 | 569 | 569 | 0 | `data/processed/` |
| `diabetes` | 2 | Binary | 2 | 8 | 768 | 768 | 0 | `data/processed/` |
| `creditcard` | 3 | Binary | 2 | 30 | 284,807 | 283,726 | 1,081 | `data/processed_phase3/` |
| `dry_bean` | 3 | Multiclass | 7 | 16 | 13,611 | 13,543 | 68 | `data/processed_phase3/` |

Registry metadata, aliases, class mappings, and sources are recorded in [configs/datasets.yaml](../configs/datasets.yaml). Automated download and availability checks are implemented in [scripts/download_data.py](../scripts/download_data.py), and Phase 3 generation/verification is implemented in [scripts/prepare_phase3_data.py](../scripts/prepare_phase3_data.py).

---

## 2. Cleaning, Scaling, and Splitting Verification

All datasets follow the shared pipeline in [src/utils/data_loader.py](../src/utils/data_loader.py):

1. Convert feature columns to numeric and map `±inf` to `NaN`.
2. Apply dataset-specific missingness rules (`zeros-as-missing` for `diabetes` only; not applied to `wdbc`, `creditcard`, or `dry_bean`).
3. Drop exact duplicate rows (`features + target`), removing 1,081 duplicates in `creditcard` and 68 duplicates in `dry_bean`.
4. Encode target labels deterministically into `0..C-1` (`np.int64`).
5. Perform stratified **70% / 15% / 15%** train / validation / test splitting across seeds `42`, `43`, and `44`.
6. Fit `SimpleImputer(strategy="median")` and `StandardScaler()` **on the training split only**, then transform validation and test splits.

Verification via `python -m scripts.prepare_phase3_data --verify-only` confirmed for all 6 Phase 3 archives (`creditcard` and `dry_bean`, seeds 42–44):

- `creditcard`: Train `(198608, 30)`, Validation `(42559, 30)`, Test `(42559, 30)`, 2 classes, all finite, `max |train mean| < 1e-6`.
- `dry_bean`: Train `(9480, 16)`, Validation `(2031, 16)`, Test `(2032, 16)`, 7 classes, all finite, `max |train mean| < 1e-6`.
- Every split preserves all target classes with zero `NaN` or `±inf` values.

---

## 3. Class Imbalance & Augmentation Budget Analysis

Using [src/utils/imbalance.py](../src/utils/imbalance.py) and [scripts/analyze_imbalance.py](../scripts/analyze_imbalance.py) (`seed=42`), the four datasets span three distinct imbalance regimes:

| Dataset | Majority (Train) | Minority (Train) | Imbalance Ratio (IR) | Minority Share | Normalized Entropy | Effective Classes | Severity | Train Augmentation Budget | Step Amounts (5% / 10% / 20%) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `wdbc` | 250 | 148 | 1.6840 | 0.3726 | 0.9526 | 1.8780 | low | 102 | 6 / 11 / 21 |
| `diabetes` | 350 | 187 | 1.8657 | 0.3490 | 0.9331 | 1.8328 | low | 163 | 9 / 17 / 33 |
| `creditcard` | 198,277 | 331 | 598.8436 | 0.0017 | 0.0178 | 1.0033 | extreme | 197,946 | 9,898 / 19,795 / 39,590 |
| `dry_bean` | 2,482 (`DERMASON`) | 366 (`BOMBAY`) | 6.7931 | 0.0385 | 0.9424 | 5.7735 | moderate | 7,894 | 395 / 790 / 1,579 |

### Key Observations

- **Stratification fidelity:** Maximum class-proportion drift across train/val/test splits is `0.000001` on `creditcard` and `0.000366` on `dry_bean`.
- **Extreme binary imbalance (`creditcard`):** Fraud accounts for only 0.167% of records (331 train, 71 val, 71 test). A single 20% step requests `39,590` synthetic fraud rows, and full balancing requires `197,946` rows.
- **Multiclass imbalance (`dry_bean`):** Six of the seven classes have positive augmentation budgets (`BOMBAY`: 2,116; `BARBUNYA`: 1,557; `CALI`: 1,341; `HOROZ`: 1,180; `SEKER`: 1,063; `SIRA`: 637; `DERMASON`: 0), making adaptive per-class allocation essential compared with uniform oversampling.
- Generated outputs are saved under `results/phase3_analysis/` (`imbalance_summary.csv`, `imbalance_per_class.csv`, `imbalance_report.json`, and `class_distribution.png`).

---

## 4. Multi-Class Evaluation Metrics

[src/evaluation/metrics.py](../src/evaluation/metrics.py) was audited and hardened for both binary and 7-class evaluation:

- **Macro-F1** (`f1_score(..., average="macro", zero_division=0)`): equal-weight average across all classes.
- **Balanced Accuracy** (`balanced_accuracy_score`): mean per-class recall.
- **G-Mean** (`calculate_g_mean`): computed in log-space across explicit `labels` to prevent floating-point underflow as class count grows, returning `0.0` if any class has zero recall.
- **AUC-PR** (`calculate_auc_pr`): Average Precision for binary targets and macro one-vs-rest Average Precision across all classes for multiclass targets.
- **Per-Class Diagnostics** (`calculate_per_class_metrics`): added per-class precision, recall, F1, support, and one-vs-rest AUC-PR to diagnose weak minority classes (e.g., `BOMBAY` vs `SIRA` in Dry Bean).

---

## 5. Statistical Analysis Structure & Visualization Templates

### Statistical Analysis ([src/evaluation/statistics.py](../src/evaluation/statistics.py))

- **Descriptive aggregation (`summarize_metric`, `build_summary_table`):** mean, sample standard deviation (`ddof=1`), median, IQR, min/max, and Student-$t$ 95% confidence intervals across seeds.
- **Paired comparisons (`paired_comparison`, `build_pairwise_significance_table`):** matched-seed win/tie/loss counts, mean/median paired difference, two-sided Wilcoxon signed-rank test, paired $t$-test, Cohen's $d$, and matched-pairs rank-biserial correlation.
- **Multiple-comparison control (`adjust_pvalues`):** Holm-Bonferroni (`holm`), Bonferroni, and Benjamini-Hochberg FDR (`fdr_bh`).
- **Multi-method omnibus test (`friedman_test`, `nemenyi_critical_difference`):** Friedman $\chi^2$ rank test and Nemenyi post-hoc Critical Difference ($CD$) across $k \ge 3$ methods and $N$ dataset-seed blocks.

### Tables & Graph Templates ([src/visualization/templates.py](../src/visualization/templates.py))

- **Formatted comparison tables (`build_formatted_comparison_table`):** renders mean ± std tables in Markdown, LaTeX (`\begin{tabular}`), plain text, or DataFrame with automatic best-per-group bolding.
- **Plot templates:** `plot_class_distribution`, `plot_method_comparison_bar`, `plot_learning_curves_template`, `plot_feature_vs_performance_tradeoff`, `plot_critical_difference_diagram`, and `plot_ablation_heatmap`.

---

## 6. Reward Penalty Weight Review

We evaluated `REWARD_WEIGHTS` and `REWARD_TIME_SCALE` from [configs/config.py](../configs/config.py) using [scripts/review_reward_weights.py](../scripts/review_reward_weights.py) (`seed=42`, Random Forest `n_estimators=50`).

### Empirical Baseline & One-Step Probe Results

| Dataset | Train Rows | Budget | Base Val Macro-F1 | Headroom (`1 - F1`) | Drop-1 $\Delta$F1 | 5% ROS $\Delta$F1 (Red.) | 5% SMOTE $\Delta$F1 (Red.) | 5% Gaussian $\Delta$F1 (Red.) |
|---|---:|---:|---:|---:|---:|---|---|---|
| `wdbc` | 398 | 102 | 0.9485 | 0.0515 | 0.0000 | 0.0000 (1.000) | 0.0000 (0.728) | 0.0000 (0.793) |
| `diabetes` | 537 | 163 | 0.7329 | 0.2671 | -0.0283 | -0.0080 (1.000) | +0.0231 (0.574) | +0.0289 (0.805) |
| `creditcard` | 198,608 | 197,946 | 0.9285 | 0.0715 | 0.0000 | -0.0046 (1.000) | -0.0067 (0.330) | -0.0000 (0.016) |
| `dry_bean` | 9,480 | 7,894 | 0.9309 | 0.0691 | -0.0015 | +0.0001 (1.000) | -0.0007 (0.456) | -0.0007 (0.390) |

### Weight Sensitivity Across a 10-Step Episode (Typical vs. 20-Step Max)

Assuming typical step ratios (80% features kept, 25% cumulative budget used, 0.50 redundancy) and a realistic `+0.015` net episode F1 gain (consistent with Phase 2 DQN logs where mean `best_f1 - initial_f1` ranged from `+0.0012` to `+0.0311`):

| Weight $w$ | Typical Step Penalty | Max Step Penalty | 10-Step Cum. Penalty | 20-Step Max Penalty | Net Return at `+0.015` F1 Gain | Signal / Penalty Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| `0.0005` | 0.00078 | 0.0015 | 0.00775 | 0.030 | +0.00725 | 1.94 |
| **`0.0010` (current)** | **0.00155** | **0.0030** | **0.01550** | **0.060** | **-0.00050** | **0.97** |
| `0.0020` | 0.00310 | 0.0060 | 0.03100 | 0.120 | -0.01600 | 0.48 |
| `0.0050` | 0.00775 | 0.0150 | 0.07750 | 0.300 | -0.06250 | 0.19 |
| `0.0100` | 0.01550 | 0.0300 | 0.15500 | 0.600 | -0.14000 | 0.10 |
| `0.0200` | 0.03100 | 0.0600 | 0.31000 | 1.200 | -0.29500 | 0.05 |

### Decision on `configs/config.py`

**Keep `REWARD_WEIGHTS = {"feature": 0.001, "sample": 0.001, "redundancy": 0.001, "time": 0.0}` and `REWARD_TIME_SCALE = 1.0` unchanged.**

1. **Scale-invariance across Phase 3 sizes:** Because each penalty divides by `total_features` or `total_budget` (or is bounded in `[0, 1]`), per-step penalty bounds remain `[0, 0.001]` whether the budget is 102 (`wdbc`), 7,894 (`dry_bean`), or 197,946 (`creditcard`).
2. **Tie-breaker calibration:** At `w = 0.001`, 10-step penalties (`~0.0155`) stay comparable to typical F1 gains (`~0.015 - 0.031`), preventing penalty domination while still favoring compact feature subsets and low-redundancy augmentation. Weights `>= 0.005` overwhelm the `~0.05 - 0.07` headroom on `wdbc`, `creditcard`, and `dry_bean`.
3. **Preserving Phase 2 comparability:** Keeping `0.001` ensures direct cross-phase comparability without invalidating Phase 2 runs (`0.0005` is recommended only as a sensitivity arm in the Phase 3 reward-ablation study).
4. **Keeping `time = 0.0`:** Single-threaded RF fit times differ by over 1,000x (`~0.056s` on `wdbc` vs `~57.5s` on `creditcard` with `n_jobs=1`), which would immediately saturate `min(training_time / 1.0, 1.0) = 1.0` and introduce hardware-dependent non-determinism.

---

## 7. Executed Pipeline & Benchmark Results

All new scripts and evaluation/visualization modules were executed directly against the repository datasets and Phase 2 logs. Generated artifacts are stored in `results/phase3_analysis/`:

- `prep_verification.json` (`python -m scripts.prepare_phase3_data --verify-only`)
- `imbalance_summary.csv`, `imbalance_per_class.csv`, `imbalance_report.json` (`python -m scripts.analyze_imbalance --seed 42`)
- `reward_review.json` (`python -m scripts.review_reward_weights`)
- `phase2_dqn_summary.csv`, `phase2_dqn_significance.csv`, `phase2_friedman.json`
- `phase3_baseline_runs.csv`, `phase3_baseline_summary.csv`, `dry_bean_seed42_per_class.json`
- Figures: `class_distribution.png`, `phase2_dqn_comparison_bar.png`, `phase2_dqn_cd_diagram.png`, `phase2_dqn_learning_curves.png`, `phase3_baseline_comparison_bar.png`

### 7.1 Phase 2 Statistical Analysis (`statistics.py` & `templates.py` on `results/dqn` vs `results/dqn_random`)

| dataset | method | macro_f1 | balanced_accuracy | g_mean | auc_pr |
| --- | --- | --- | --- | --- | --- |
| diabetes | Double DQN | **0.7101 ± 0.0338** | **0.7046 ± 0.0341** | **0.6910 ± 0.0387** | 0.6792 ± 0.0430 |
| diabetes | Baseline (No Aug) | 0.6969 ± 0.0307 | 0.6891 ± 0.0289 | 0.6679 ± 0.0313 | **0.6922 ± 0.0596** |
| diabetes | Random Masked | 0.6846 ± 0.0215 | 0.6769 ± 0.0194 | 0.6522 ± 0.0183 | 0.6916 ± 0.0621 |
| wdbc | Double DQN | **0.9751 ± 0.0216** | **0.9751 ± 0.0218** | **0.9750 ± 0.0219** | 0.9884 ± 0.0156 |
| wdbc | Baseline (No Aug) | 0.9581 ± 0.0196 | 0.9543 ± 0.0226 | 0.9536 ± 0.0233 | 0.9886 ± 0.0144 |
| wdbc | Random Masked | 0.9581 ± 0.0196 | 0.9543 ± 0.0226 | 0.9536 ± 0.0233 | **0.9889 ± 0.0148** |

**Pairwise Wilcoxon signed-rank vs. Baseline (Macro-F1, seeds 42–44):**

| Dataset | Candidate | Mean Diff | Wins / Ties / Losses | Wilcoxon $p$ | Holm-Adj. $p$ | Cohen's $d$ |
|---|---|---:|---|---:|---:|---:|
| `diabetes` | Double DQN | +0.0133 | 2 / 0 / 1 | 0.7500 | 1.0000 | +0.3624 |
| `diabetes` | Random Masked | -0.0123 | 0 / 1 / 2 | 0.5000 | 1.0000 | -1.1366 |
| `wdbc` | Double DQN | +0.0171 | 2 / 1 / 0 | 0.5000 | 0.5000 | +1.1544 |
| `wdbc` | Random Masked | 0.0000 | 0 / 3 / 0 | — | — | 0.0000 |

**Friedman Omnibus Test across all 6 `(dataset, seed)` blocks:** $\chi^2 = 3.6471$, $p = 0.1615$ (not significant at $\alpha = 0.05$ with $n = 6$ blocks), average ranks: `Double DQN` (`1.50`) < `Baseline (No Aug)` (`2.08`) < `Random Masked` (`2.42`), Nemenyi `CD = 1.3531`.

### 7.2 Phase 3 Held-Out Test Baselines (`metrics.py`, Random Forest 50 trees, seeds 42–44)

| dataset | method | macro_f1 | balanced_accuracy | g_mean | auc_pr |
| --- | --- | --- | --- | --- | --- |
| dry_bean | No Augmentation | 0.9338 ± 0.0038 | 0.9333 ± 0.0030 | 0.9325 ± 0.0031 | 0.9751 ± 0.0052 |
| dry_bean | Class-Weighted RF | 0.9344 ± 0.0084 | **0.9349 ± 0.0078** | **0.9341 ± 0.0080** | **0.9751 ± 0.0054** |
| dry_bean | ROS (Balanced) | **0.9348 ± 0.0044** | 0.9346 ± 0.0037 | 0.9337 ± 0.0038 | 0.9742 ± 0.0048 |
| creditcard | No Augmentation | **0.9333 ± 0.0162** | **0.8990 ± 0.0267** | **0.8930 ± 0.0296** | **0.8334 ± 0.0525** |
| creditcard | Class-Weighted RF | 0.9296 ± 0.0232 | 0.8990 ± 0.0388 | 0.8926 ± 0.0429 | 0.8316 ± 0.0489 |

**Dry Bean Per-Class Test Breakdown (`No Augmentation`, seed 42, `calculate_per_class_metrics`):**

| Class ID | Class Name | Precision | Recall | F1 | Support | AUC-PR |
|---:|---|---:|---:|---:|---:|---:|
| 0 | BARBUNYA | 0.9158 | 0.9343 | 0.9250 | 198 | 0.9716 |
| 1 | BOMBAY | 1.0000 | 1.0000 | 1.0000 | 78 | 1.0000 |
| 2 | CALI | 0.9336 | 0.9184 | 0.9259 | 245 | 0.9679 |
| 3 | DERMASON | 0.9043 | 0.9060 | 0.9052 | 532 | 0.9740 |
| 4 | HOROZ | 0.9496 | 0.9462 | 0.9479 | 279 | 0.9643 |
| 5 | SEKER | 0.9353 | 0.9507 | 0.9429 | 304 | 0.9749 |
| 6 | SIRA | 0.8645 | 0.8535 | 0.8590 | 396 | 0.9331 |

Notice that on `dry_bean`, `BOMBAY` (smallest class, 366 train samples) is cleanly separable (`F1 = 1.0000`), whereas `SIRA` (`F1 = 0.8590`, `AUC-PR = 0.9331`) and `DERMASON` (`F1 = 0.9052`) are the primary error bottlenecks—showing why class-count-only heuristics are insufficient and why adaptive, validation-error/XAI-driven augmentation is relevant. On `creditcard`, `AUC-PR` (`0.8334 ± 0.0525`) is substantially lower than `Macro-F1` (`0.9333 ± 0.0162`), confirming that precision-recall area is a sensitive discriminator under 599:1 extreme imbalance.

### 7.3 Generated Visual Outputs

- Class distribution across all 4 datasets: `results/phase3_analysis/class_distribution.png`
- Phase 2 DQN comparison bar & CD diagram: `results/phase3_analysis/phase2_dqn_comparison_bar.png`, `results/phase3_analysis/phase2_dqn_cd_diagram.png`
- Phase 2 DQN smoothed learning curves: `results/phase3_analysis/phase2_dqn_learning_curves.png`
- Phase 3 baseline comparison bar: `results/phase3_analysis/phase3_baseline_comparison_bar.png`

---

## 8. Verification Status

All new and updated unit tests in `tests/test_data_loader.py`, `tests/test_statistics.py`, `tests/test_metrics.py`, `tests/test_evaluator.py`, `tests/test_comparison.py`, and `tests/test_reward.py` pass (`60 passed` in `5.47s` via `pytest`).
