"""Baseline methods the RL agents are compared against (spec section 9).

The seven baselines, in the order of the project plan:

    No Augmentation       original training data, all features
    ROS                   balance classes with random oversampling
    SMOTE                 balance classes with SMOTE
    ADASYN                balance classes with ADASYN
    Mutual Information    keep the top-k features by mutual information
    RFE                   keep the top-k features by recursive elimination
    Select-then-Augment   select features first, then augment in that space

Fairness rules (so that differences come from the method, not the setup)
------------------------------------------------------------------------
* Every baseline uses the same Random Forest as the environment
  (``N_ESTIMATORS`` trees, or ``LIGHT_N_ESTIMATORS`` in light mode) seeded
  with the run seed, and the same train / validation / test splits.
* Augmentation baselines call the SAME toolbox as the agent (``src.augmentation``)
  and use the same budget: each class is raised to the majority-class count,
  i.e. the whole environment budget is spent.
* A method that cannot run for a class (``infeasible_reason``) leaves that class
  unaugmented and records why in ``skipped_classes``. It is never replaced by
  another method.
* Feature selection uses TRAINING data only. The number of features k is
  chosen by validation Macro-F1 (ties -> fewer features). The test set is
  scored exactly once, at the end, with the chosen mask.

Data format
-----------
``data`` is a dict with ``X_train, y_train, X_val, y_val, X_test, y_test``
(NumPy arrays; optional ``feature_names``). Member 5's ``load_dataset`` is
expected to return this. ``quick_split`` below is a stand-in until then.

Note: ``compute_metrics`` is a local copy so the baselines can run before
Member 5's ``metrics.py`` exists. Once that module is ready, import its
function here instead, so every method is scored by the same code.
"""

import json
import time

import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from configs import config
from src.augmentation import augment, infeasible_reason
from src.feature_selection.selector import (
    candidate_ks,
    choose_k,
    rank_features,
    top_k_mask,
)


BASELINE_NAMES = (
    "No Augmentation",
    "ROS",
    "SMOTE",
    "ADASYN",
    "Mutual Information",
    "RFE",
    "Select-then-Augment",
)

METRIC_NAMES = ("macro_f1", "balanced_accuracy", "g_mean", "auc_pr")


# ---------------------------------------------------------------------------
# Metrics (local copy; see module docstring)
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, y_prob, classes):
    """Macro-F1, balanced accuracy, G-mean and AUC-PR.

    * G-mean: geometric mean of the per-class recalls (0 if any class has
      recall 0).
    * AUC-PR: area under the precision-recall curve (average precision),
      one-vs-rest per class and averaged, so it is defined for binary and
      multi-class data alike. ``y_prob`` columns follow ``classes``.
    """

    classes = np.asarray(classes)

    y_prob = np.asarray(y_prob)

    if y_prob.shape != (len(y_true), len(classes)):

        raise ValueError("y_prob must have one column per class")

    macro_f1 = f1_score(
        y_true, y_pred, labels=classes, average="macro", zero_division=0
    )

    recalls = recall_score(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )

    average_precisions = [
        average_precision_score(y_true == c, y_prob[:, j])
        for j, c in enumerate(classes)
        if np.any(y_true == c)
    ]

    return {
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "g_mean": float(np.prod(recalls) ** (1.0 / len(recalls))),
        "auc_pr": float(np.mean(average_precisions))
        if average_precisions else 0.0,
    }


# ---------------------------------------------------------------------------
# Data (stand-in for Member 5's load_dataset)
# ---------------------------------------------------------------------------

def quick_split(X, y, seed=42, feature_names=None):
    """Stratified 70 / 15 / 15 split; scaler fitted on the training part only."""

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, random_state=seed, stratify=y_rest
    )

    scaler = StandardScaler().fit(X_train)

    return {
        "X_train": scaler.transform(X_train), "y_train": y_train,
        "X_val": scaler.transform(X_val), "y_val": y_val,
        "X_test": scaler.transform(X_test), "y_test": y_test,
        "feature_names": feature_names,
    }


def _check_data(data):

    for key in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"):

        if key not in data:

            raise ValueError(f"data is missing {key!r}")

    classes = np.unique(data["y_train"])

    for key in ("y_val", "y_test"):

        if not np.array_equal(np.unique(data[key]), classes):

            raise ValueError(
                f"{key} must contain exactly the training classes {classes}"
            )

    return classes


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _make_model(seed, light_mode):

    return RandomForestClassifier(
        n_estimators=(
            config.LIGHT_N_ESTIMATORS if light_mode else config.N_ESTIMATORS
        ),
        random_state=seed,
        n_jobs=1
    )


def _fit(X, y, mask, seed, light_mode):
    """Train on the kept columns. Returns (model, fit time in seconds)."""

    model = _make_model(seed, light_mode)

    start = time.perf_counter()

    model.fit(X[:, mask], y)

    return model, time.perf_counter() - start


def _evaluate(model, X, y, mask, classes):

    if not np.array_equal(model.classes_, classes):

        raise ValueError("Model classes differ from the dataset classes")

    return compute_metrics(
        y,
        model.predict(X[:, mask]),
        model.predict_proba(X[:, mask]),
        classes
    )


def augment_to_balance(X, y, method, rng):
    """Raise every class to the majority count with ``method`` (toolbox).

    Returns ``(X_new, y_new, n_added, skipped)``. ``skipped`` maps a class to
    the reason the method could not run for it; such a class is left as is.
    All samples are generated from the ORIGINAL rows ``X, y``.
    """

    classes, counts = np.unique(y, return_counts=True)

    majority = counts.max()

    X_parts, y_parts, skipped = [X], [y], {}

    for c, count in zip(classes, counts):

        budget = int(majority - count)

        if budget <= 0:

            continue

        reason = infeasible_reason(X, y, c, method, budget)

        if reason is not None:

            skipped[int(c)] = reason

            continue

        X_added, y_added = augment(X, y, c, method, budget, rng)

        X_parts.append(X_added)

        y_parts.append(y_added)

    X_new = np.vstack(X_parts)

    y_new = np.concatenate(y_parts)

    return X_new, y_new, len(y_new) - len(y), skipped


def _class_counts(y):

    classes, counts = np.unique(y, return_counts=True)

    return {int(c): int(n) for c, n in zip(classes, counts)}


def _result(name, seed, light_mode, mask, model_info, val, test, started,
            selector=None, method=None, k_candidates=None):
    """Assemble the result dictionary shared by every baseline."""

    return {
        "baseline": name,
        "seed": int(seed),
        "light_mode": bool(light_mode),
        "n_features": int(len(mask)),
        "selected_features": int(mask.sum()),
        "feature_mask": [bool(v) for v in mask],
        "samples_added": int(model_info["added"]),
        "train_class_counts": _class_counts(model_info["y_train"]),
        "augmentation_method": method,
        "selector": selector,
        "k_candidates": (
            None if k_candidates is None
            else {int(k): float(v) for k, v in k_candidates.items()}
        ),
        "skipped_classes": model_info["skipped"],
        "val": val,
        "test": test,
        "fit_time": float(model_info["fit_time"]),
        "total_time": float(time.perf_counter() - started),
    }


# ---------------------------------------------------------------------------
# The three kinds of baseline
# ---------------------------------------------------------------------------

def _run_augmentation_only(name, method, data, seed, light_mode):
    """No Augmentation (method None), ROS, SMOTE or ADASYN; all features."""

    started = time.perf_counter()

    classes = _check_data(data)

    X, y = data["X_train"], data["y_train"]

    added, skipped = 0, {}

    if method is not None:

        X, y, added, skipped = augment_to_balance(
            X, y, method, np.random.default_rng(seed)
        )

    mask = np.ones(X.shape[1], dtype=bool)

    model, fit_time = _fit(X, y, mask, seed, light_mode)

    info = {"added": added, "skipped": skipped, "y_train": y,
            "fit_time": fit_time}

    return _result(
        name, seed, light_mode, mask, info,
        _evaluate(model, data["X_val"], data["y_val"], mask, classes),
        _evaluate(model, data["X_test"], data["y_test"], mask, classes),
        started, method=method
    )


def _run_selection(name, selector, data, seed, light_mode, method=None):
    """Mutual Information / RFE, optionally followed by augmentation.

    With ``method`` set this is Select-then-Augment: the training rows are
    reduced to the selected columns FIRST and augmented in that space.
    """

    started = time.perf_counter()

    classes = _check_data(data)

    X, y = data["X_train"], data["y_train"]

    n_features = X.shape[1]

    n_estimators = (
        config.LIGHT_N_ESTIMATORS if light_mode else config.N_ESTIMATORS
    )

    # Ranking uses training data only.
    order = rank_features(selector, X, y, seed, n_estimators)

    trials, val_scores = {}, {}

    for k in candidate_ks(n_features):

        mask = top_k_mask(order, k, n_features)

        X_k, y_k, added, skipped = X[:, mask], y, 0, {}

        if method is not None:

            # Fresh generator per candidate: results do not depend on the
            # order in which the k values are tried.
            X_k, y_k, added, skipped = augment_to_balance(
                X_k, y, method, np.random.default_rng(seed)
            )

        # The model is trained on the kept columns only, so give _fit a mask
        # that selects every column of the (already reduced) matrix.
        model, fit_time = _fit(
            X_k, y_k, np.ones(X_k.shape[1], dtype=bool), seed, light_mode
        )

        val_metrics = _evaluate(
            model, data["X_val"][:, mask], data["y_val"],
            np.ones(X_k.shape[1], dtype=bool), classes
        )

        val_scores[k] = val_metrics["macro_f1"]

        trials[k] = (mask, model, fit_time, added, skipped, y_k, val_metrics)

    best_k = choose_k(val_scores)

    mask, model, fit_time, added, skipped, y_k, val_metrics = trials[best_k]

    # The one and only look at the test set.
    test_metrics = _evaluate(
        model, data["X_test"][:, mask], data["y_test"],
        np.ones(int(mask.sum()), dtype=bool), classes
    )

    info = {"added": added, "skipped": skipped, "y_train": y_k,
            "fit_time": fit_time}

    return _result(
        name, seed, light_mode, mask, info, val_metrics, test_metrics,
        started, selector=selector, method=method, k_candidates=val_scores
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_baseline(name, data, seed=42, light_mode=False,
                 selector=None, method=None):
    """Run one baseline; returns a result dictionary (see ``_result``).

    ``selector`` / ``method`` only matter for "Select-then-Augment" and
    default to ``config.BASELINE_SELECTOR`` / ``BASELINE_AUGMENTATION_METHOD``.
    """

    if name == "No Augmentation":

        return _run_augmentation_only(name, None, data, seed, light_mode)

    if name in ("ROS", "SMOTE", "ADASYN"):

        return _run_augmentation_only(name, name, data, seed, light_mode)

    if name == "Mutual Information":

        return _run_selection(name, "MI", data, seed, light_mode)

    if name == "RFE":

        return _run_selection(name, "RFE", data, seed, light_mode)

    if name == "Select-then-Augment":

        return _run_selection(
            name,
            selector or config.BASELINE_SELECTOR,
            data, seed, light_mode,
            method=method or config.BASELINE_AUGMENTATION_METHOD
        )

    raise ValueError(
        f"Unknown baseline {name!r}. Available: {list(BASELINE_NAMES)}"
    )


def run_all_baselines(data, seeds=(42, 43, 44), names=None, light_mode=False):
    """Run the chosen baselines (default: all seven) for every seed."""

    names = BASELINE_NAMES if names is None else names

    return [
        run_baseline(name, data, seed, light_mode)
        for name in names
        for seed in seeds
    ]


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def summarise_results(results, split="test"):
    """Mean and standard deviation (population, ddof=0) per baseline.

    Returns ``{baseline: {column: (mean, std)}}`` for the four metrics plus
    selected_features, samples_added, fit_time and total_time. ``split`` is
    ``"test"`` (final reporting) or ``"val"``.
    """

    grouped = {}

    for result in results:

        grouped.setdefault(result["baseline"], []).append(result)

    summary = {}

    for name, runs in grouped.items():

        columns = {m: [r[split][m] for r in runs] for m in METRIC_NAMES}

        for key in ("selected_features", "samples_added",
                    "fit_time", "total_time"):

            columns[key] = [r[key] for r in runs]

        summary[name] = {
            key: (float(np.mean(v)), float(np.std(v)))
            for key, v in columns.items()
        }

    return summary


def format_results_table(summary):
    """Plain-text table of ``summarise_results`` output."""

    header = (
        f"{'Baseline':<22}{'Macro-F1':>16}{'Bal.Acc':>16}{'G-mean':>16}"
        f"{'AUC-PR':>16}{'#Feat':>12}{'#Added':>12}{'Time(s)':>14}"
    )

    lines = [header, "-" * len(header)]

    def cell(pair, width, digits=4):

        return f"{pair[0]:.{digits}f}±{pair[1]:.{digits}f}".rjust(width)

    for name, row in summary.items():

        lines.append(
            f"{name:<22}"
            + cell(row["macro_f1"], 16)
            + cell(row["balanced_accuracy"], 16)
            + cell(row["g_mean"], 16)
            + cell(row["auc_pr"], 16)
            + cell(row["selected_features"], 12, 1)
            + cell(row["samples_added"], 12, 1)
            + cell(row["total_time"], 14, 2)
        )

    return "\n".join(lines)


def save_results(results, path):
    """Write the raw per-run results to a JSON file."""

    with open(path, "w", encoding="utf-8") as handle:

        json.dump(results, handle, indent=2)
