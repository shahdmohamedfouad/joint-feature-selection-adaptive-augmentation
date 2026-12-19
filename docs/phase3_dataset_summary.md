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
The dataset is highly imbalanced, with approximately 599 normal transactions for every fraudulent transaction in the training set.

The original class distribution is preserved. No pre-processing oversampling is applied to validation or test data. Imbalance-aware evaluation metrics will be used, including Macro-F1, Balanced Accuracy, G-Mean, and AUC-PR.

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
