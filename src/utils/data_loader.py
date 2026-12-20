
"""
Data pipeline (Member 5).

Implements the data loading contract:
    load_dataset(name, seed) -> dict

Returns:
    X_train, y_train, X_val, y_val, X_test, y_test, feature_names

Features:
- Stratified 70/15/15 train/validation/test split.
- Imputation and scaling fitted on training data only.
- Finite float feature matrices.
- Integer-encoded target labels.
- Phase 2 datasets: WDBC and Diabetes.
- Phase 3 datasets: Credit Card Fraud and Dry Bean.

Additional utilities:
    dataset_summary(name, seed)
    save_processed(name, seed)
    load_processed(name, seed)
    export_wdbc_csv()
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ---------------------------------------------------------------
# Project paths and configuration
# ---------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PHASE3_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_phase3"

TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Avoid creating very large CSV files.
MAX_ROWS_FOR_CSV_EXPORT = 20000

AVAILABLE_DATASETS = (
    "wdbc",
    "diabetes",
    "creditcard",
    "dry_bean",
)


# ---------------------------------------------------------------
# Dataset aliases
# ---------------------------------------------------------------

DATASET_ALIASES = {
    "wdbc": "wdbc",
    "breast_cancer": "wdbc",
    "wisconsin": "wdbc",

    "diabetes": "diabetes",
    "pima": "diabetes",
    "pima_diabetes": "diabetes",

    "creditcard": "creditcard",
    "credit_card": "creditcard",
    "credit-card": "creditcard",
    "credit_card_fraud": "creditcard",
    "fraud": "creditcard",

    "dry_bean": "dry_bean",
    "drybean": "dry_bean",
    "dry-bean": "dry_bean",
}


# WDBC feature names
_WDBC_BASE = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]

WDBC_FEATURES = (
    [f"{b}_mean" for b in _WDBC_BASE]
    + [f"{b}_se" for b in _WDBC_BASE]
    + [f"{b}_worst" for b in _WDBC_BASE]
)


# Pima zero-as-missing columns
_PIMA_ZERO_AS_MISSING = [
    ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"],
    ["plas", "pres", "skin", "insu", "mass"],
]

_PIMA_TARGET_COLUMNS = ["Outcome", "class"]


def _log(verbose, message=""):
    if verbose:
        print(message)


def _resolve_name(name):
    """Resolve dataset aliases to canonical dataset names."""

    key = str(name).lower().strip()

    if key not in DATASET_ALIASES:
        raise ValueError(
            f"Unknown dataset: {name}. "
            "Supported datasets: wdbc, diabetes, creditcard, dry_bean."
        )

    return DATASET_ALIASES[key]


def _get_data_directory():
    """Return the directory containing raw datasets."""

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}"
        )

    return DATA_DIR


# ---------------------------------------------------------------
# Raw dataset loaders
# ---------------------------------------------------------------

def _load_wdbc(data_dir):
    """Load Wisconsin Diagnostic Breast Cancer (B=0, M=1)."""

    file_path = data_dir / "wdbc.data"

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    columns = ["ID", "Diagnosis"] + WDBC_FEATURES

    df = pd.read_csv(
        file_path,
        header=None,
        names=columns
    )

    # ID is an identifier, not a predictive feature.
    df = df.drop(columns=["ID"])

    X = df.drop(columns=["Diagnosis"])

    y = (
        df["Diagnosis"]
        .astype(str)
        .str.strip()
        .map({"B": 0, "M": 1})
    )

    if y.isna().any():
        raise ValueError(
            "WDBC Diagnosis column contains values other than B/M."
        )

    return X, y, 0


def _load_diabetes(data_dir):
    """Load Pima Diabetes; zero values in selected columns become NaN."""

    file_path = data_dir / "diabetes.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_csv(file_path)

    target = next(
        (c for c in _PIMA_TARGET_COLUMNS if c in df.columns),
        None
    )

    if target is None:
        raise ValueError(
            "Diabetes dataset must contain an 'Outcome' or 'class' "
            f"column. Found: {df.columns.tolist()}"
        )

    X = df.drop(columns=[target])
    y = df[target]

    # OpenML may store labels as text.
    if y.dtype == object:
        y = (
            y.astype(str)
            .str.strip()
            .map({
                "tested_negative": 0,
                "tested_positive": 1,
                "0": 0,
                "1": 1,
            })
        )

    zero_as_missing = next(
        (
            cols
            for cols in _PIMA_ZERO_AS_MISSING
            if all(c in X.columns for c in cols)
        ),
        None
    )

    if zero_as_missing is None:
        raise ValueError(
            "Unrecognized Pima column names; cannot locate the "
            f"zero-as-missing columns. Found: {X.columns.tolist()}"
        )

    n_zero_missing = 0

    for column in zero_as_missing:
        n_zero_missing += int((X[column] == 0).sum())
        X[column] = X[column].replace(0, np.nan)

    return X, y, n_zero_missing


def _load_creditcard(data_dir):
    """Load Credit Card Fraud Detection dataset."""

    candidates = [
        data_dir / "creditcard.csv",
        data_dir / "creditcard" / "creditcard.csv",
        data_dir / "creditcard.csv.zip",
    ]
    file_path = next((p for p in candidates if p.exists()), None)

    if file_path is None:
        raise FileNotFoundError(
            f"File not found: {candidates[0]} "
            "(run 'python -m scripts.download_data --datasets creditcard')"
        )

    df = pd.read_csv(file_path)

    if "Class" not in df.columns:
        raise ValueError(
            "Credit Card dataset must contain 'Class'."
        )

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Keep all original 30 features, including Time and Amount.
    return X, y, 0


def _load_dry_bean(data_dir):
    """Load Dry Bean multiclass classification dataset."""

    candidates = [
        data_dir / "dry_bean_extracted" / "DryBeanDataset" / "Dry_Bean_Dataset.xlsx",
        data_dir / "DryBeanDataset" / "Dry_Bean_Dataset.xlsx",
        data_dir / "dry_bean" / "Dry_Bean_Dataset.xlsx",
        data_dir / "Dry_Bean_Dataset.xlsx",
        data_dir / "dry_bean.csv",
    ]
    file_path = next((p for p in candidates if p.exists()), None)

    if file_path is None:
        raise FileNotFoundError(
            f"File not found: {candidates[0]} "
            "(run 'python -m scripts.download_data --datasets dry_bean')"
        )

    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    if "Class" not in df.columns:
        raise ValueError(
            "Dry Bean dataset must contain 'Class'."
        )

    X = df.drop(columns=["Class"])
    y = df["Class"]

    return X, y, 0


_LOADERS = {
    "wdbc": _load_wdbc,
    "diabetes": _load_diabetes,
    "creditcard": _load_creditcard,
    "dry_bean": _load_dry_bean,
}


# ---------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------

def _prepare_labels(y):
    """Encode target labels as integers 0..C-1."""

    if pd.isna(y).any():
        raise ValueError(
            "Target column contains missing values."
        )

    encoder = LabelEncoder()

    y_encoded = encoder.fit_transform(y).astype(np.int64)

    if len(np.unique(y_encoded)) < 2:
        raise ValueError(
            "Dataset must contain at least two classes."
        )

    return y_encoded


def _clean(X, y, verbose):
    """Convert features to numeric and remove invalid/duplicate rows."""

    X = X.apply(pd.to_numeric, errors="coerce")

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove rows with missing targets.
    valid_target = y.notna()

    X = X.loc[valid_target].reset_index(drop=True)
    y = y.loc[valid_target].reset_index(drop=True)

    # Drop features that are entirely missing.
    empty_cols = X.columns[X.isna().all()].tolist()

    if empty_cols:
        _log(
            verbose,
            f"Dropping all-missing features: {empty_cols}"
        )

        X = X.drop(columns=empty_cols)

    # Remove exact duplicate rows using features + target.
    combined = X.copy()

    combined["_target"] = y.to_numpy()

    duplicated = combined.duplicated()

    duplicate_count = int(duplicated.sum())

    if duplicate_count > 0:
        combined = (
            combined.loc[~duplicated]
            .reset_index(drop=True)
        )

    y = combined.pop("_target")
    X = combined

    # Rows with identical features but different labels.
    conflicting = int(
        X.duplicated(keep=False).sum()
    )

    return X, y, duplicate_count, conflicting


def _split(X, y, seed):
    """Perform stratified 70/15/15 split."""

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=VAL_SIZE + TEST_SIZE,
        random_state=seed,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        random_state=seed,
        stratify=y_temp,
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    )


# ---------------------------------------------------------------
# Public API: load_dataset
# ---------------------------------------------------------------

def _validate_splits(X_train, y_train, X_val, y_val, X_test, y_test, feature_names):
    """Validate shapes, finiteness, and class alignment across all splits."""

    n_features = len(feature_names)
    train_classes = np.unique(y_train)

    if len(train_classes) < 2:
        raise ValueError("Dataset must contain at least two classes.")

    for split_name, split_X, split_y in [
        ("Train", X_train, y_train),
        ("Validation", X_val, y_val),
        ("Test", X_test, y_test),
    ]:
        if split_X.ndim != 2 or split_X.shape[1] != n_features:
            raise ValueError(
                f"{split_name} has shape {split_X.shape}; "
                f"expected (N, {n_features})."
            )

        if len(split_X) != len(split_y) or len(split_X) == 0:
            raise ValueError(
                f"{split_name} feature and label lengths must match and be non-zero."
            )

        if not np.isfinite(split_X).all():
            raise ValueError(
                f"{split_name} contains invalid feature values."
            )

        if not np.array_equal(np.unique(split_y), train_classes):
            raise ValueError(
                f"{split_name} does not contain all target classes."
            )


def load_dataset(name, seed=42, verbose=False, allow_processed_fallback=True):
    """
    Load, clean, preprocess and split a dataset.

    Supported datasets:
        wdbc
        diabetes
        creditcard
        dry_bean

    If the raw dataset file is unavailable locally and
    ``allow_processed_fallback=True``, loads the pre-processed splits for
    ``seed`` from ``data/processed*`` when available.

    Returns:
        Dictionary containing:
            X_train, y_train
            X_val, y_val
            X_test, y_test
            feature_names
    """

    dataset_name = _resolve_name(name)

    try:
        data_dir = _get_data_directory()
        X, y, n_zero_missing = _LOADERS[dataset_name](data_dir)
    except FileNotFoundError:
        processed_file = _processed_path(dataset_name, seed).with_suffix(".npz")
        if allow_processed_fallback and processed_file.exists():
            _log(
                verbose,
                f"Raw file unavailable for '{dataset_name}'; "
                f"loading processed splits from {processed_file}."
            )
            return _load_npz(processed_file)
        raise

    n_raw = len(X)

    # 2. Clean data.
    X, y, duplicate_count, conflicting = _clean(
        X,
        y,
        verbose
    )

    # 3. Encode target labels.
    y = _prepare_labels(y)

    feature_names = X.columns.tolist()

    X = X.to_numpy(dtype=float)

    # 4. Check class distribution.
    classes, class_counts = np.unique(
        y,
        return_counts=True
    )

    if np.min(class_counts) < 7:
        raise ValueError(
            "Each class needs at least 7 samples for a "
            "stratified 70/15/15 split."
        )

    # 5. Split before fitting preprocessing objects.
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = _split(X, y, seed)

    # 6. Imputation: fit on training data only.
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_test = imputer.transform(X_test)

    # 7. Scaling: fit on training data only.
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)

    # 8. Validate data contract.
    _validate_splits(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names
    )
    n_features = len(feature_names)

    # 9. Report.
    _log(verbose, f"\nDataset: {dataset_name}")
    _log(verbose, f"Raw samples: {n_raw}")
    _log(
        verbose,
        f"Zeros treated as missing: {n_zero_missing}"
    )
    _log(
        verbose,
        f"Missing values before imputation: {int(np.isnan(X).sum())}"
    )
    _log(
        verbose,
        f"Duplicate rows removed: {duplicate_count}"
    )
    _log(
        verbose,
        f"Rows with conflicting labels: {conflicting}"
    )
    _log(verbose, f"Samples after cleaning: {len(X)}")
    _log(verbose, f"Features: {n_features}")
    _log(
        verbose,
        "Class distribution: "
        f"{dict(zip(classes.tolist(), class_counts.tolist()))}"
    )

    _log(verbose, "\nSplit results:")
    _log(verbose, f"Train:      {X_train.shape}")
    _log(verbose, f"Validation: {X_val.shape}")
    _log(verbose, f"Test:       {X_test.shape}")

    return {
        "X_train": X_train,
        "y_train": np.asarray(y_train, dtype=np.int64),

        "X_val": X_val,
        "y_val": np.asarray(y_val, dtype=np.int64),

        "X_test": X_test,
        "y_test": np.asarray(y_test, dtype=np.int64),

        "feature_names": feature_names,
    }


# ---------------------------------------------------------------
# Dataset summary and class imbalance analysis
# ---------------------------------------------------------------

def dataset_summary(name, seed=42, data=None):
    """
    Analyze class distribution and imbalance.

    Uses existing processed files when available.
    This avoids reprocessing large raw datasets unnecessarily.

    Returns:
        DataFrame with:
            dataset
            split
            samples
            per-class counts
            minority_share
            imbalance_ratio
            features
    """

    dataset_name = _resolve_name(name)

    if data is None:
        processed_file = (
            _processed_path(dataset_name, seed).with_suffix(".npz")
        )

        if processed_file.exists():
            data = load_processed(dataset_name, seed)
        else:
            data = load_dataset(dataset_name, seed=seed)

    y_all = np.concatenate([
        data["y_train"],
        data["y_val"],
        data["y_test"],
    ])

    classes = np.unique(y_all)

    rows = []

    for split_name, y in [
        ("all", y_all),
        ("train", data["y_train"]),
        ("val", data["y_val"]),
        ("test", data["y_test"]),
    ]:

        counts = np.array([
            (y == c).sum()
            for c in classes
        ])

        row = {
            "split": split_name,
            "samples": int(len(y)),
        }

        for c, n in zip(classes, counts):
            row[f"class_{c}"] = int(n)

        row["minority_share"] = round(
            float(counts.min() / len(y)),
            4
        )

        row["imbalance_ratio"] = round(
            float(counts.max() / counts.min()),
            3
        )

        rows.append(row)

    summary = pd.DataFrame(rows)

    summary.insert(
        0,
        "dataset",
        dataset_name
    )

    summary["features"] = len(data["feature_names"])

    return summary


# ---------------------------------------------------------------
# Processed splits on disk
# ---------------------------------------------------------------

SPLIT_KEYS = [
    "X_train",
    "y_train",
    "X_val",
    "y_val",
    "X_test",
    "y_test",
]


def _processed_path(name, seed):
    """
    Return the correct output path.

    Phase 2:
        data/processed/

    Phase 3:
        data/processed_phase3/
    """

    dataset_name = _resolve_name(name)

    if dataset_name in ("creditcard", "dry_bean"):
        output_dir = PHASE3_PROCESSED_DIR
    else:
        output_dir = PROCESSED_DIR

    return output_dir / f"{dataset_name}_seed{seed}"


def save_processed(name, seed=42, export_csv=True):
    """
    Save processed dataset splits.

    Saves:
        dataset_seed42.npz
        dataset_seed42.json

    Optional CSV files are exported only when the total
    number of samples does not exceed MAX_ROWS_FOR_CSV_EXPORT.
    """

    dataset_name = _resolve_name(name)

    data = load_dataset(dataset_name, seed=seed)

    base = _processed_path(dataset_name, seed)

    base.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save arrays.
    np.savez_compressed(
        base.with_suffix(".npz"),
        feature_names=np.array(data["feature_names"]),
        **{
            key: data[key]
            for key in SPLIT_KEYS
        },
    )

    # Dataset-specific preprocessing metadata.
    if dataset_name == "diabetes":
        preprocessing = [
            "zeros-as-missing",
            "duplicate removal",
            "median imputation fitted on train",
            "standard scaling fitted on train",
        ]
    else:
        preprocessing = [
            "duplicate removal",
            "median imputation fitted on train",
            "standard scaling fitted on train",
        ]

    # Metadata.
    metadata = {
        "dataset": dataset_name,
        "seed": seed,

        "split": {
            "train": TRAIN_SIZE,
            "val": VAL_SIZE,
            "test": TEST_SIZE,
        },

        "preprocessing": preprocessing,

        "feature_names": data["feature_names"],

        "shapes": {
            key: list(data[key].shape)
            for key in SPLIT_KEYS
        },

        "class_counts": {
            split: {
                str(c): int(n)
                for c, n in zip(
                    *np.unique(
                        data[f"y_{split}"],
                        return_counts=True
                    )
                )
            }
            for split in ["train", "val", "test"]
        },
    }

    with open(
        base.with_suffix(".json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2
        )

    # Optional CSV export with size protection.
    if export_csv:

        total_rows = sum(
            len(data[f"X_{split}"])
            for split in ["train", "val", "test"]
        )

        if total_rows <= MAX_ROWS_FOR_CSV_EXPORT:

            base.mkdir(exist_ok=True)

            for split in ["train", "val", "test"]:

                df = pd.DataFrame(
                    data[f"X_{split}"],
                    columns=data["feature_names"]
                )

                df["label"] = data[f"y_{split}"]

                df.to_csv(
                    base / f"{split}.csv",
                    index=False
                )

        else:
            print(
                f"CSV export skipped for {dataset_name}: "
                f"{total_rows:,} rows exceed the "
                f"{MAX_ROWS_FOR_CSV_EXPORT:,}-row limit."
            )

    return base.with_suffix(".npz")


def _load_npz(path):
    """Load and validate processed dataset splits from an NPZ archive."""

    with np.load(path, allow_pickle=False) as npz:
        data = {
            "X_train": np.asarray(npz["X_train"], dtype=float),
            "y_train": np.asarray(npz["y_train"], dtype=np.int64),
            "X_val": np.asarray(npz["X_val"], dtype=float),
            "y_val": np.asarray(npz["y_val"], dtype=np.int64),
            "X_test": np.asarray(npz["X_test"], dtype=float),
            "y_test": np.asarray(npz["y_test"], dtype=np.int64),
            "feature_names": npz["feature_names"].tolist(),
        }

    _validate_splits(
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        data["X_test"],
        data["y_test"],
        data["feature_names"],
    )

    return data


def load_processed(name, seed=42):
    """
    Load saved processed splits.

    Falls back to load_dataset() if the NPZ file does not exist.
    """

    path = _processed_path(name, seed).with_suffix(".npz")

    if not path.exists():
        return load_dataset(name, seed=seed, allow_processed_fallback=False)

    return _load_npz(path)


# ---------------------------------------------------------------
# WDBC CSV export utility
# ---------------------------------------------------------------

def export_wdbc_csv():
    """
    Export raw WDBC data with a header.

    This is an optional utility for WDBC only.
    """

    data_dir = _get_data_directory()

    file_path = data_dir / "wdbc.data"

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        header=None,
        names=["id", "diagnosis"] + WDBC_FEATURES
    )

    df.insert(
        2,
        "label",
        df["diagnosis"].map({
            "B": 0,
            "M": 1,
        })
    )

    out_path = data_dir / "wdbc.csv"

    df.to_csv(
        out_path,
        index=False
    )

    return out_path


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

if __name__ == "__main__":

    print("Dataset summary utility")
    print(
        "This entry point reads existing processed files "
        "when available."
    )

    for dataset in [
        "wdbc",
        "diabetes",
        "creditcard",
        "dry_bean",
    ]:

        print("\n" + "-" * 60)
        print(f"Dataset: {dataset}")

        try:
            summary = dataset_summary(dataset, seed=42)

            print(
                summary.to_string(index=False)
            )

        except FileNotFoundError as error:
            print(f"Skipped: {error}")

        except Exception as error:
            print(f"Error: {error}")
