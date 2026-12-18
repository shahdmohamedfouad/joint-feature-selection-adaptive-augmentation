"""Public interface of the augmentation toolbox (spec section 4).

The environment talks to the toolbox only through these functions:

    can_augment(X_original, y_original, target_class, method, n) -> bool
    augment(X_original, y_original, target_class, method, n, rng) -> (X_added, y_added)

``n`` is the *effective* count (already limited by the budgets). ``rng`` is a
``numpy.random.Generator``; the environment passes ``self.np_random`` so runs
are reproducible from ``env.reset(seed=...)``.

Guarantees of ``augment``
-------------------------
* Returns only the NEW rows: ``X_added`` is ``(n, F)`` float, ``y_added`` is
  ``(n,)`` and holds the target class. Column order is the original one.
* The inputs are never modified.
* If the requested method cannot run, ``InfeasibleAugmentationError`` is
  raised. There is no fallback to another method.
* If anything produced the wrong number of rows, wrong width or non-finite
  values, ``AugmentationError`` is raised instead of returning the result.

How to add a method later (Phase 3: latent-space sampling)
----------------------------------------------------------
Write ``<name>_infeasible_reason`` and ``<name>_generate`` in
``strategies.py`` (or a new module), then add one line to ``_METHODS`` below.
The name must also appear in ``config.AUGMENTATION_METHODS`` for the
environment to offer it; changing that list changes the action-space size.
"""

import numpy as np

from src.augmentation import strategies as st
from src.augmentation.strategies import (
    AugmentationError,
    InfeasibleAugmentationError,
    UnknownMethodError,
)


# method name -> (feasibility check, generator)
_METHODS = {
    "SMOTE": (st.smote_infeasible_reason, st.smote_generate),
    "ADASYN": (st.adasyn_infeasible_reason, st.adasyn_generate),
    "ROS": (st.ros_infeasible_reason, st.ros_generate),
    "Gaussian": (st.gaussian_infeasible_reason, st.gaussian_generate),
}

SUPPORTED_METHODS = tuple(_METHODS)


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def _lookup(method):

    if method not in _METHODS:

        raise UnknownMethodError(
            f"Unknown augmentation method {method!r}. "
            f"Supported methods: {list(SUPPORTED_METHODS)}"
        )

    return _METHODS[method]


def _as_arrays(X_original, y_original):
    """Return the inputs as arrays (the same objects if they already are)."""

    X = np.asarray(X_original)

    y = np.asarray(y_original)

    if X.ndim != 2:

        raise ValueError("X_original must be a 2-D array")

    if y.ndim != 1:

        raise ValueError("y_original must be a 1-D array")

    if len(X) != len(y):

        raise ValueError("X_original and y_original have different lengths")

    return X, y


def _as_count(n):
    """``n`` as a Python int; booleans and non-integral values are rejected."""

    if isinstance(n, (bool, np.bool_)) or int(n) != n:

        raise ValueError(f"n must be an integer, got {n!r}")

    return int(n)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def infeasible_reason(X_original, y_original, target_class, method, n):
    """Why ``augment`` would fail for this request, or ``None`` if it can run.

    Useful for decision logs and for explaining a masked action in the GUI.
    """

    reason_fn, _ = _lookup(method)

    X, y = _as_arrays(X_original, y_original)

    if _as_count(n) <= 0:

        return "the requested sample count is not positive"

    return reason_fn(X, y, target_class)


def can_augment(X_original, y_original, target_class, method, n):
    """True if ``augment`` can produce ``n`` rows with ``method`` for the class.

    Raises ``UnknownMethodError`` for a method name the toolbox does not
    implement (a typo should be loud, not silently masked).
    """

    return infeasible_reason(
        X_original, y_original, target_class, method, n
    ) is None


def augment(X_original, y_original, target_class, method, n, rng):
    """Generate exactly ``n`` new rows of ``target_class`` using ``method``."""

    _, generate_fn = _lookup(method)

    X, y = _as_arrays(X_original, y_original)

    n = _as_count(n)

    if n <= 0:

        raise InfeasibleAugmentationError(
            f"{method}: the requested sample count must be positive, got {n}"
        )

    X_added = np.asarray(generate_fn(X, y, target_class, n, rng), dtype=float)

    y_added = np.full(n, target_class, dtype=y.dtype)

    _verify(X_added, n, X.shape[1], method)

    return X_added, y_added


def _verify(X_added, n, n_features, method):
    """Last line of defence: never hand back a wrongly sized or bad result."""

    if X_added.shape != (n, n_features):

        raise AugmentationError(
            f"{method} produced shape {X_added.shape}, "
            f"expected {(n, n_features)}"
        )

    if not np.all(np.isfinite(X_added)):

        raise AugmentationError(f"{method} produced non-finite values")
