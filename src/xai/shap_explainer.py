"""SHAP explanations and weak-region detection (Member 6, Phase 2).

Contract (docs/spec.md, Section 7):

    shap_fn(model, X_reference_selected, feature_mask, classes) -> (F, C)
    weak_region_fn(y_val, probabilities, classes)               -> (C,)

* ``shap_fn`` returns the mean absolute SHAP value of every feature for every
  class, in the ORIGINAL feature order. Dropped features are 0. The values are
  raw: ``src/environment/state.py`` normalises them by the global maximum.
* ``weak_region_fn`` returns one weakness score per class in [0, 1].
* ``SHAPCache`` decides when SHAP must be recomputed: at reset, every
  ``refresh_interval`` steps (3 by default) and whenever the feature mask
  changes. It is cleared on reset.
"""

import numpy as np

try:  # SHAP is optional at import time so the rest of the project still loads.
    import shap
except ImportError:  # pragma: no cover - reported clearly when used
    shap = None


DEFAULT_REFRESH_INTERVAL = 3
DEFAULT_MAX_REFERENCE_ROWS = 100


# -------------------------------------------------------------------------
# 1. Raw SHAP values
# -------------------------------------------------------------------------

def _require_shap():
    if shap is None:
        raise ImportError(
            "The 'shap' package is required for the XAI module. "
            "Install it with: pip install shap"
        )


def compute_shap_values(model, X_selected):
    """SHAP values of a fitted tree model, always shaped (n_rows, n_cols, n_model_classes).

    Handles the different output formats of SHAP versions (list per class,
    3-D array, or 2-D array for a single output).
    """

    _require_shap()

    X_selected = np.asarray(X_selected, dtype=float)

    explainer = shap.TreeExplainer(model)

    values = explainer.shap_values(X_selected, check_additivity=False)

    if isinstance(values, list):
        values = np.stack([np.asarray(v) for v in values], axis=-1)

    values = np.asarray(values, dtype=float)

    if values.ndim == 2:
        # Single output: the same importance explains every class.
        values = values[:, :, None]

    if values.ndim != 3 or values.shape[:2] != X_selected.shape:
        raise ValueError(
            f"Unexpected SHAP output shape {values.shape} for input {X_selected.shape}"
        )

    return values


def shap_fn(model, X_reference_selected, feature_mask, classes):
    """Mean |SHAP| per (feature, class) in the original feature order.

    Parameters
    ----------
    model : fitted tree classifier (e.g. the environment's Random Forest)
    X_reference_selected : (n, k) training rows restricted to the kept features
    feature_mask : (F,) Boolean mask, k of the entries are True
    classes : (C,) class labels in the environment's encoded order

    Returns
    -------
    np.ndarray of shape (F, C); rows of dropped features are 0.
    """

    feature_mask = np.asarray(feature_mask, dtype=bool)

    classes = np.asarray(classes)

    n_features = feature_mask.shape[0]

    n_classes = classes.shape[0]

    X_reference_selected = np.asarray(X_reference_selected, dtype=float)

    if X_reference_selected.ndim != 2 or X_reference_selected.shape[1] != feature_mask.sum():
        raise ValueError(
            "X_reference_selected must have one column per kept feature: "
            f"got shape {X_reference_selected.shape}, kept features {int(feature_mask.sum())}"
        )

    result = np.zeros((n_features, n_classes), dtype=float)

    if X_reference_selected.shape[0] == 0:
        return result

    values = compute_shap_values(model, X_reference_selected)

    importance = np.abs(values).mean(axis=0)   # (k, n_model_classes)

    model_classes = np.asarray(getattr(model, "classes_", classes))

    kept_idx = np.flatnonzero(feature_mask)

    for model_col, label in enumerate(model_classes):
        if importance.shape[1] == 1:
            column = importance[:, 0]
        else:
            column = importance[:, model_col]

        positions = np.flatnonzero(classes == label)

        for c in positions:
            result[kept_idx, c] = column

    # A class the model never saw keeps zeros; non-finite values are removed.
    result[~np.isfinite(result)] = 0.0

    return result


# -------------------------------------------------------------------------
# 2. Weak-region detection
# -------------------------------------------------------------------------

def weak_region_fn(y_val, probabilities, classes, error_weight=0.5):
    """Weakness of each class in [0, 1].

    For the validation rows of class ``c``:

        misclassification = share of rows whose predicted class is not ``c``
        soft_error        = mean (1 - predicted probability of ``c``)

        weak[c] = error_weight * misclassification + (1 - error_weight) * soft_error

    ``soft_error`` also catches rows that are right but uncertain, i.e. rows
    that lie near the decision boundary. A class without validation rows
    gets 0. ``probabilities`` columns follow the order of ``classes``.
    """

    y_val = np.asarray(y_val)

    classes = np.asarray(classes)

    probabilities = np.asarray(probabilities, dtype=float)

    n_classes = classes.shape[0]

    if probabilities.ndim != 2 or probabilities.shape != (y_val.shape[0], n_classes):
        raise ValueError(
            f"probabilities must have shape ({y_val.shape[0]}, {n_classes}), "
            f"got {probabilities.shape}"
        )

    if not 0.0 <= error_weight <= 1.0:
        raise ValueError("error_weight must be in [0, 1]")

    predicted = classes[np.argmax(probabilities, axis=1)]

    scores = np.zeros(n_classes, dtype=float)

    for c, label in enumerate(classes):
        rows = y_val == label

        if not rows.any():
            continue

        misclassification = float(np.mean(predicted[rows] != label))

        soft_error = float(np.mean(1.0 - probabilities[rows, c]))

        scores[c] = error_weight * misclassification + (1.0 - error_weight) * soft_error

    return np.clip(np.nan_to_num(scores, nan=0.0), 0.0, 1.0)


# -------------------------------------------------------------------------
# 3. Cache
# -------------------------------------------------------------------------

class SHAPCache:
    """Keeps the last SHAP matrix and recomputes it only when needed."""

    def __init__(self, refresh_interval=DEFAULT_REFRESH_INTERVAL):
        if int(refresh_interval) < 1:
            raise ValueError("refresh_interval must be >= 1")

        self.refresh_interval = int(refresh_interval)

        self.clear()

    def clear(self):
        self.value = None
        self.mask = None
        self.step = None
        self.n_computations = 0
        self.n_hits = 0

    def needs_refresh(self, step, feature_mask):
        if self.value is None:
            return True

        if not np.array_equal(self.mask, feature_mask):
            return True

        return (step - self.step) >= self.refresh_interval

    def get(self, step, feature_mask, compute):
        """Return the cached matrix, or call ``compute()`` and store its result."""

        feature_mask = np.asarray(feature_mask, dtype=bool)

        if self.needs_refresh(step, feature_mask):
            self.value = np.asarray(compute(), dtype=float)
            self.mask = feature_mask.copy()
            self.step = int(step)
            self.n_computations += 1
        else:
            self.n_hits += 1

        return self.value.copy()


# -------------------------------------------------------------------------
# 4. Comparison helpers
# -------------------------------------------------------------------------

def global_importance(shap_matrix):
    """(F,) importance summed over classes."""

    return np.asarray(shap_matrix, dtype=float).sum(axis=1)


def compare_shap(before, after, feature_names=None, top_k=5):
    """Compare two (F, C) SHAP matrices, e.g. before and after augmentation."""

    before = np.asarray(before, dtype=float)

    after = np.asarray(after, dtype=float)

    if before.shape != after.shape:
        raise ValueError("SHAP matrices must have the same shape")

    n_features = before.shape[0]

    names = list(feature_names) if feature_names is not None else [
        f"f{i}" for i in range(n_features)
    ]

    g_before = global_importance(before)

    g_after = global_importance(after)

    def _ranks(x):
        order = np.argsort(-x, kind="stable")
        ranks = np.empty(n_features, dtype=float)
        ranks[order] = np.arange(n_features)
        return ranks

    r_before, r_after = _ranks(g_before), _ranks(g_after)

    if np.std(r_before) > 0 and np.std(r_after) > 0:
        spearman = float(np.corrcoef(r_before, r_after)[0, 1])
    else:
        spearman = 1.0

    delta = g_after - g_before

    gained = np.argsort(-delta)[:top_k]

    lost = np.argsort(delta)[:top_k]

    top_before = set(np.argsort(-g_before)[:top_k])

    top_after = set(np.argsort(-g_after)[:top_k])

    return {
        "spearman_rank_correlation": spearman,
        "top_k_overlap": len(top_before & top_after) / max(1, top_k),
        "top_before": [names[i] for i in np.argsort(-g_before)[:top_k]],
        "top_after": [names[i] for i in np.argsort(-g_after)[:top_k]],
        "gained_importance": [
            {"feature": names[i], "delta": float(delta[i])} for i in gained if delta[i] > 0
        ],
        "lost_importance": [
            {"feature": names[i], "delta": float(delta[i])} for i in lost if delta[i] < 0
        ],
    }
