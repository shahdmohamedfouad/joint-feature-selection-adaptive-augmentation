# Phase 3 – Dataset Summary

## 1. Credit Card Fraud Detection

### Dataset Description
Binary classification dataset for detecting fraudulent credit card transactions.

- Raw dataset: `data/raw/creditcard.csv`
- Original samples: 284,807
- Features: 30
- Target: `Class`
- Classes:
  - 0: Normal transactions
  - 1: Fraudulent transactions

### Data Split

| Split | Samples | Features |
|---|---:|---:|
| Train | 198,608 | 30 |
| Validation | 42,559 | 30 |
| Test | 42,559 | 30 |

### Class Distribution

| Split | Normal (0) | Fraud (1) |
|---|---:|---:|
| Train | 198,277 | 331 |
| Validation | 42,488 | 71 |
| Test | 42,488 | 71 |

### Class Imbalance
The dataset is highly imbalanced, with approximately 599 normal transactions for every fraudulent transaction in the training set (`imbalance_ratio = 598.844` overall; `minority_share = 0.0017`).

The original class distribution is preserved. No pre-processing oversampling is applied to validation or test data. Imbalance-aware evaluation metrics will be used, including Macro-F1, Balanced Accuracy, G-Mean, and AUC-PR.

- Training augmentation budget (`majority - minority`): **197,946**
- Nominal per-step augmentation amounts (5% / 10% / 20%): **9,898 / 19,795 / 39,590**

---

## 2. Dry Bean Dataset

### Dataset Description
Multiclass classification dataset for identifying seven types of dry beans using physical measurements.

- Raw dataset: `data/raw/dry_bean_extracted/DryBeanDataset/Dry_Bean_Dataset.xlsx`
- Original samples: 13,611
- Features: 16
- Target: `Class`
- Number of classes: 7

### Class Mapping

| Encoded Label | Original Class |
|---:|---|
| 0 | BARBUNYA |
| 1 | BOMBAY |
| 2 | CALI |
| 3 | DERMASON |
| 4 | HOROZ |
| 5 | SEKER |
| 6 | SIRA |

### Data Split

| Split | Samples | Features |
|---|---:|---:|
| Train | 9,480 | 16 |
| Validation | 2,031 | 16 |
| Test | 2,032 | 16 |

### Class Distribution

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| BARBUNYA | 925 | 199 | 198 |
| BOMBAY | 366 | 78 | 78 |
| CALI | 1,141 | 244 | 245 |
| DERMASON | 2,482 | 532 | 532 |
| HOROZ | 1,302 | 279 | 279 |
| SEKER | 1,419 | 304 | 304 |
| SIRA | 1,845 | 395 | 396 |

### Class Imbalance
Overall imbalance ratio between the largest (`DERMASON`, 3,546) and smallest (`BOMBAY`, 522) classes is **6.793** (`minority_share = 0.0385`, normalized Shannon entropy `0.9424`, effective classes `5.7735`).

- Training augmentation budget across the 6 minority classes: **7,894** (`BARBUNYA`: 1,557; `BOMBAY`: 2,116; `CALI`: 1,341; `HOROZ`: 1,180; `SEKER`: 1,063; `SIRA`: 637; `DERMASON`: 0)
- Nominal per-step augmentation amounts (5% / 10% / 20%): **395 / 790 / 1,579**

---

## 3. Data Preparation Methodology

Both Phase 3 datasets use the following preparation pipeline:

1. Load the raw dataset.
2. Remove duplicate records.
3. Apply median imputation fitted on training data.
4. Apply StandardScaler fitted on training data.
5. Split data into training, validation, and test sets using stratified sampling.

**Note:** Zero-as-missing treatment is specific to the Pima Diabetes dataset and is not applied to the Phase 3 datasets.

### Split Ratios

| Split | Ratio |
|---|---:|
| Train | 70% |
| Validation | 15% |
| Test | 15% |

### Random Seeds

The datasets were prepared using three random seeds:

- 42
- 43
- 44

### Data Quality Validation

All six processed dataset files were checked.

- No NaN values in features.
- No infinite values in features.
- No missing target labels.
- All target classes are represented in every split.
- Credit Card contains 30 features and 2 classes.
- Dry Bean contains 16 features and 7 classes.

### Output Location

All Phase 3 processed files are stored separately under:

`data/processed_phase3/`

The existing Phase 2 processed datasets (WDBC and Pima Diabetes) under `data/processed/` remain unchanged.

### Related Scripts & Analysis Artifacts

- Dataset configuration registry: `configs/datasets.yaml`
- Download / status utility: `python -m scripts.download_data --status`
- Phase 3 preparation & verification: `python -m scripts.prepare_phase3_data --verify-only`
- Class imbalance diagnostics: `python -m scripts.analyze_imbalance --out-dir results/phase3_analysis`
- Reward weight review: `python -m scripts.review_reward_weights --out-json results/phase3_analysis/reward_review.json`
- Detailed Phase 3 report: `docs/phase3_data_report.md`
