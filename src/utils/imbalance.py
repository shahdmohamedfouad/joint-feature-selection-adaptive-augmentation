"""Class imbalance diagnostics and augmentation budget analysis.

Provides reusable functions for analyzing binary and multiclass class
distributions across Phase 2 (WDBC, Pima Diabetes) and Phase 3
(Credit Card Fraud, Dry Bean) datasets.
"""

import math

import numpy as np
import pandas as pd

from configs import config
from src.utils.data_loader import (
    AVAILABLE_DATASETS,
    _resolve_name,
    load_dataset,
)


def classify_imbalance_severity(imbalance_ratio):
    """Categorize imbalance severity from majority-to-minority ratio."""

    if imbalance_ratio < 2.0:
        return "low"
    if imbalance_ratio < 10.0:
        return "moderate"
    if imbalance_ratio < 100.0:
        return "high"
    return "extreme"


def analyze_class_distribution(y, class_names=None):
    """Compute class counts, imbalance ratios, entropy, and severity.

    Parameters
    ----------
    y : array-like
        1D array of integer or categorical labels.
    class_names : dict or sequence, optional
        Optional mapping from class label to display name.
    """

    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or len(y_arr) == 0:
        raise ValueError("y must be a non-empty 1D array.")

    classes, counts = np.unique(y_arr, return_counts=True)
    n_samples = int(len(y_arr))
    n_classes = int(len(classes))

    if n_classes < 2:
        raise ValueError("Class imbalance analysis requires at least two classes.")

    counts_int = [int(c) for c in counts]
    probs = counts.astype(float) / n_samples

    max_idx = int(np.argmax(counts))
    min_idx = int(np.argmin(counts))

    majority_count = counts_int[max_idx]
    minority_count = counts_int[min_idx]
    imbalance_ratio = float(majority_count / minority_count)
    minority_share = float(minority_count / n_samples)

    # Shannon entropy (bits) and normalized entropy in [0, 1].
    entropy = float(-np.sum(probs * np.log2(probs)))
    max_entropy = float(np.log2(n_classes))
    normalized_entropy = float(entropy / max_entropy) if max_entropy > 0 else 0.0

    # Simpson reciprocal diversity (effective number of balanced classes).
    effective_classes = float(1.0 / np.sum(probs ** 2))
    gini_diversity = float(1.0 - np.sum(probs ** 2))

    counts_dict = {}
    proportions_dict = {}
    per_class_ir = {}

    for cls, cnt, prob in zip(classes, counts_int, probs):
        key = int(cls) if isinstance(cls, (np.integer, int)) else str(cls)
        counts_dict[key] = cnt
        proportions_dict[key] = round(float(prob), 6)
        per_class_ir[key] = round(float(majority_count / cnt), 4)

    result = {
        "n_samples": n_samples,
        "n_classes": n_classes,
        "counts": counts_dict,
        "proportions": proportions_dict,
        "per_class_ir": per_class_ir,
        "majority_class": int(classes[max_idx])
        if isinstance(classes[max_idx], (np.integer, int))
        else str(classes[max_idx]),
        "majority_count": majority_count,
        "minority_class": int(classes[min_idx])
        if isinstance(classes[min_idx], (np.integer, int))
        else str(classes[min_idx]),
        "minority_count": minority_count,
        "imbalance_ratio": round(imbalance_ratio, 4),
        "minority_share": round(minority_share, 6),
        "shannon_entropy": round(entropy, 4),
        "normalized_entropy": round(normalized_entropy, 4),
        "effective_classes": round(effective_classes, 4),
        "gini_diversity": round(gini_diversity, 4),
        "severity": classify_imbalance_severity(imbalance_ratio),
    }

    if class_names is not None:
        if isinstance(class_names, dict):
            result["class_names"] = {k: class_names.get(k, str(k)) for k in counts_dict}
        else:
            result["class_names"] = {
                k: class_names[i] if i < len(class_names) else str(k)
                for i, k in enumerate(counts_dict)
            }

    return result


def compute_augmentation_budget(y_train, ratios=None):
    """Compute FeatureAugmentationEnv-compatible class and total budgets."""

    if ratios is None:
        ratios = tuple(config.AUGMENTATION_RATIOS)

    y_arr = np.asarray(y_train)
    if y_arr.ndim != 1 or len(y_arr) == 0:
        raise ValueError("y_train must be a non-empty 1D array.")

    classes, counts = np.unique(y_arr, return_counts=True)
    majority_count = int(np.max(counts))

    class_budgets = {
        (int(c) if isinstance(c, (np.integer, int)) else str(c)): int(majority_count - n)
        for c, n in zip(classes, counts)
    }
    total_budget = int(sum(class_budgets.values()))

    nominal_amounts = {}
    for ratio in ratios:
        nominal = max(1, math.ceil(total_budget * float(ratio))) if total_budget > 0 else 0
        nominal_amounts[float(ratio)] = int(nominal)

    return {
        "majority_count": majority_count,
        "class_budgets": class_budgets,
        "total_budget": total_budget,
        "budget_to_train_ratio": round(float(total_budget / len(y_arr)), 4),
        "nominal_amounts": nominal_amounts,
    }


def analyze_dataset_imbalance(name, seed=42, data=None, class_names=None):
    """Analyze class imbalance across all splits of a dataset."""

    canonical = _resolve_name(name)
    if data is None:
        data = load_dataset(canonical, seed=seed)

    y_all = np.concatenate([data["y_train"], data["y_val"], data["y_test"]])

    splits = {}
    for split_name, y_split in (
        ("all", y_all),
        ("train", data["y_train"]),
        ("val", data["y_val"]),
        ("test", data["y_test"]),
    ):
        splits[split_name] = analyze_class_distribution(y_split, class_names=class_names)

    # Check stratification fidelity: max deviation in class proportion across splits.
    all_props = splits["all"]["proportions"]
    max_prop_drift = 0.0
    for split_name in ("train", "val", "test"):
        split_props = splits[split_name]["proportions"]
        for cls_key, base_prop in all_props.items():
            drift = abs(split_props.get(cls_key, 0.0) - base_prop)
            if drift > max_prop_drift:
                max_prop_drift = drift

    budget = compute_augmentation_budget(data["y_train"])

    return {
        "dataset": canonical,
        "seed": int(seed),
        "n_features": int(data["X_train"].shape[1]),
        "n_classes": splits["all"]["n_classes"],
        "splits": splits,
        "stratification_max_drift": round(float(max_prop_drift), 6),
        "augmentation_budget": budget,
    }


def build_imbalance_table(datasets=AVAILABLE_DATASETS, seed=42):
    """Build a summary DataFrame comparing imbalance across datasets."""

    rows = []
    for name in datasets:
        report = analyze_dataset_imbalance(name, seed=seed)
        train_info = report["splits"]["train"]
        all_info = report["splits"]["all"]
        budget = report["augmentation_budget"]

        row = {
            "dataset": report["dataset"],
            "seed": report["seed"],
            "features": report["n_features"],
            "classes": report["n_classes"],
            "total_samples": all_info["n_samples"],
            "train_samples": train_info["n_samples"],
            "val_samples": report["splits"]["val"]["n_samples"],
            "test_samples": report["splits"]["test"]["n_samples"],
            "majority_count_train": train_info["majority_count"],
            "minority_count_train": train_info["minority_count"],
            "imbalance_ratio": all_info["imbalance_ratio"],
            "minority_share": all_info["minority_share"],
            "normalized_entropy": all_info["normalized_entropy"],
            "effective_classes": all_info["effective_classes"],
            "severity": all_info["severity"],
            "augmentation_budget": budget["total_budget"],
            "stratification_max_drift": report["stratification_max_drift"],
        }
        for ratio, amt in budget["nominal_amounts"].items():
            pct = int(round(ratio * 100))
            row[f"nominal_{pct}pct"] = amt
        rows.append(row)

    return pd.DataFrame(rows)


def build_per_class_table(datasets=AVAILABLE_DATASETS, seed=42, class_name_map=None):
    """Build a long-format DataFrame of per-class counts and IR across splits."""

    rows = []
    for name in datasets:
        canonical = _resolve_name(name)
        names = class_name_map.get(canonical) if class_name_map else None
        report = analyze_dataset_imbalance(canonical, seed=seed, class_names=names)

        all_split = report["splits"]["all"]
        train_split = report["splits"]["train"]
        val_split = report["splits"]["val"]
        test_split = report["splits"]["test"]
        budgets = report["augmentation_budget"]["class_budgets"]

        for cls_key in all_split["counts"]:
            cls_label = (
                names.get(cls_key, str(cls_key))
                if isinstance(names, dict)
                else str(cls_key)
            )
            rows.append(
                {
                    "dataset": canonical,
                    "class_id": cls_key,
                    "class_name": cls_label,
                    "total_count": all_split["counts"][cls_key],
                    "train_count": train_split["counts"][cls_key],
                    "val_count": val_split["counts"][cls_key],
                    "test_count": test_split["counts"][cls_key],
                    "proportion": all_split["proportions"][cls_key],
                    "ir_vs_majority": all_split["per_class_ir"][cls_key],
                    "train_aug_budget": budgets[cls_key],
                }
            )

    return pd.DataFrame(rows)
