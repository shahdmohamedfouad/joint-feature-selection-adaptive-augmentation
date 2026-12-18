"""The four augmentation algorithms: ROS, SMOTE, ADASYN and Gaussian.

Every method comes as a pair of functions with the same signatures:

    <method>_infeasible_reason(X_all, y_all, target_class, ...) -> str | None
        ``None`` means the method can run for this class. Otherwise the string
        says *why not*; the same text is used for error messages and logs.

    <method>_generate(X_all, y_all, target_class, n, rng, ...) -> X_new
        Returns exactly ``n`` new rows with all F original columns. It raises
        ``InfeasibleAugmentationError`` if the method cannot run. It never
        switches to a different method on its own.

Common rules (spec section 4)
-----------------------------
* The *source* is always the original training data; nothing is modified.
* Samples are generated in the full feature space. The feature mask only
  affects what the classifier sees, never what is generated.
* ``n`` rows are produced by construction (one draw -> one row), so the count
  can never be "approximately n".
* Feasibility depends on the class, not on ``n``: all methods sample with
  replacement, so any ``n >= 1`` is fine once the class itself is usable.

Distance note: SMOTE and ADASYN search for neighbours. Distances are computed
on features divided by their training standard deviation, so one large-valued
feature (for example "area" in Breast Cancer) cannot dominate on unscaled data.
If the data is already standardised this changes almost nothing. The new
sample itself is always interpolated in the original feature space.
"""

import weakref

import numpy as np

from configs import config


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class AugmentationError(Exception):
    """Base class for every error raised by the augmentation toolbox."""


class InfeasibleAugmentationError(AugmentationError):
    """The requested method cannot run for this class / data."""


class UnknownMethodError(AugmentationError, ValueError):
    """The method name is not one the toolbox implements."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _require_feasible(method, target_class, reason):
    """Raise a clear error if ``reason`` says the method cannot run."""

    if reason is not None:

        raise InfeasibleAugmentationError(
            f"{method} is not feasible for class {target_class}: {reason}"
        )


def _feature_scale(X_all):
    """Per-feature scale for distance computation (std, or 1 if constant)."""

    scale = np.asarray(X_all, dtype=float).std(axis=0)

    return np.where(scale > 0, scale, 1.0)


def _nearest_neighbours(queries, reference, k, exclude=None):
    """Indices of the k nearest ``reference`` rows for every query row.

    ``queries`` (m, F) and ``reference`` (r, F) are compared with Euclidean
    distance. ``exclude`` is an optional (m,) array: ``exclude[i]`` is the row
    of ``reference`` that must not be returned for query ``i`` (a point is
    not its own neighbour). The caller must ensure ``k`` is no larger than the
    number of allowed reference rows. Returns an (m, k) integer array; the
    neighbours of a row are not sorted by distance.
    """

    squared = (
        (queries ** 2).sum(axis=1)[:, None]
        + (reference ** 2).sum(axis=1)[None, :]
        - 2.0 * (queries @ reference.T)
    )

    # Rounding can make a tiny distance slightly negative.
    np.maximum(squared, 0.0, out=squared)

    if exclude is not None:

        squared[np.arange(len(queries)), exclude] = np.inf

    return np.argpartition(squared, k - 1, axis=1)[:, :k]


def _check_k(k_neighbors, default):
    """Use the configured k unless one is given; it must be a positive int."""

    k = default if k_neighbors is None else k_neighbors

    if int(k) != k or k < 1:

        raise ValueError(f"k_neighbors must be a positive integer, got {k}")

    return int(k)


def _within_class_reason(X_c):
    """Why interpolation between rows of one class is impossible, or None."""

    if len(X_c) == 0:

        return "the class has no training rows"

    if len(X_c) < 2:

        return "needs at least 2 rows in the class"

    if not np.ptp(X_c, axis=0).any():

        return "all rows of the class are identical"

    return None


def _interpolate(X_c, Z_c, base_idx, k, rng):
    """SMOTE-style interpolation for the class rows ``X_c``.

    For each entry of ``base_idx`` (an index into the class rows) pick one of
    that row's ``k`` nearest *class* neighbours at random and return a point
    on the segment between them: ``x + u * (neighbour - x)`` with u ~ U(0, 1).

    ``Z_c`` is ``X_c`` in distance space. Neighbours are only computed for the
    distinct base rows that were drawn, which keeps memory small for big
    classes.
    """

    unique_base, inverse = np.unique(base_idx, return_inverse=True)

    neighbours = _nearest_neighbours(
        Z_c[unique_base],
        Z_c,
        k,
        exclude=unique_base
    )

    chosen = rng.integers(0, k, size=len(base_idx))

    neighbour_idx = neighbours[inverse, chosen]

    weight = rng.random((len(base_idx), 1))

    base = X_c[base_idx]

    return base + weight * (X_c[neighbour_idx] - base)


# ---------------------------------------------------------------------------
# ROS - random oversampling
# ---------------------------------------------------------------------------

def ros_infeasible_reason(X_all, y_all, target_class):

    if not np.any(y_all == target_class):

        return "the class has no training rows"

    return None


def ros_generate(X_all, y_all, target_class, n, rng):
    """Duplicate ``n`` randomly chosen rows of the class (with replacement)."""

    _require_feasible(
        "ROS", target_class, ros_infeasible_reason(X_all, y_all, target_class)
    )

    X_c = X_all[y_all == target_class]

    picked = rng.integers(0, len(X_c), size=n)

    return X_c[picked].copy()


# ---------------------------------------------------------------------------
# SMOTE
# ---------------------------------------------------------------------------

def _smote_k(n_class, k_neighbors):
    """Effective k: the configured value, lowered for very small classes."""

    return min(_check_k(k_neighbors, config.SMOTE_K_NEIGHBORS), n_class - 1)


def smote_infeasible_reason(X_all, y_all, target_class, k_neighbors=None):

    _check_k(k_neighbors, config.SMOTE_K_NEIGHBORS)

    return _within_class_reason(X_all[y_all == target_class])


def smote_generate(X_all, y_all, target_class, n, rng, k_neighbors=None):
    """SMOTE: interpolate between a class row and one of its class neighbours.

    The ``n`` base rows are drawn uniformly (with replacement) from the class.
    """

    X_c = X_all[y_all == target_class]

    _require_feasible("SMOTE", target_class, _within_class_reason(X_c))

    k = _smote_k(len(X_c), k_neighbors)

    Z_c = X_c / _feature_scale(X_all)

    base_idx = rng.integers(0, len(X_c), size=n)

    return _interpolate(X_c, Z_c, base_idx, k, rng)


# ---------------------------------------------------------------------------
# ADASYN
# ---------------------------------------------------------------------------
#
# ADASYN (He et al., 2008) is SMOTE with a focus on hard regions: class rows
# whose neighbourhood contains many rows of OTHER classes get more synthetic
# samples. For every class row i:
#
#       r_i = (neighbours of i, among its k nearest rows in the WHOLE training
#              set, that belong to another class) / k
#
# and base rows are chosen with probability r_i / sum(r). The textbook version
# creates round(n * r_i / sum(r)) samples per row, which only approximately
# sums to n. Drawing the ``n`` base rows with those probabilities has the same
# expected allocation but always yields exactly ``n`` rows (spec requirement).

# The density ratios need a nearest-neighbour search against the whole training
# set, which is the most expensive step in the toolbox and does not change
# while the environment runs (the original data is read-only). They are cached
# per (data, class, k). Only arrays that are marked read-only are cached, so a
# caller that edits its own array in place can never get stale results.

_RATIO_CACHE = {}

_RATIO_CACHE_LIMIT = 64


def _compute_density_ratios(X_all, y_all, target_class, k, chunk=256):
    """The r_i values described above, one per row of the class."""

    Z = np.asarray(X_all, dtype=float) / _feature_scale(X_all)

    class_rows = np.where(y_all == target_class)[0]

    ratios = np.empty(len(class_rows), dtype=float)

    # Chunking keeps the (rows x training size) distance matrix small, which
    # matters for large datasets such as Credit Card Fraud in Phase 3.
    for start in range(0, len(class_rows), chunk):

        rows = class_rows[start:start + chunk]

        neighbours = _nearest_neighbours(Z[rows], Z, k, exclude=rows)

        ratios[start:start + len(rows)] = np.mean(
            y_all[neighbours] != target_class,
            axis=1
        )

    return ratios


def _density_ratios(X_all, y_all, target_class, k):

    cacheable = not X_all.flags.writeable and not y_all.flags.writeable

    key = (id(X_all), id(y_all), int(target_class), int(k))

    if cacheable:

        entry = _RATIO_CACHE.get(key)

        # id() can be reused after garbage collection, so also check that the
        # weak references still point at these very arrays.
        if entry and entry[0]() is X_all and entry[1]() is y_all:

            return entry[2]

    ratios = _compute_density_ratios(X_all, y_all, target_class, k)

    if cacheable:

        if len(_RATIO_CACHE) >= _RATIO_CACHE_LIMIT:

            _RATIO_CACHE.clear()

        ratios.setflags(write=False)

        _RATIO_CACHE[key] = (
            weakref.ref(X_all),
            weakref.ref(y_all),
            ratios
        )

    return ratios


def _adasyn_plan(X_all, y_all, target_class, k_neighbors):
    """Return ``(reason, ratios)``; ``ratios`` is None when infeasible."""

    k_config = _check_k(k_neighbors, config.ADASYN_K_NEIGHBORS)

    X_c = X_all[y_all == target_class]

    reason = _within_class_reason(X_c)

    if reason is not None:

        return reason, None

    if np.all(y_all == target_class):

        return "there are no rows of other classes", None

    ratios = _density_ratios(
        X_all,
        y_all,
        target_class,
        min(k_config, len(X_all) - 1)
    )

    if ratios.sum() <= 0:

        return (
            "no row of the class has a neighbour from another class "
            "(ADASYN has no hard region to focus on)"
        ), None

    return None, ratios


def adasyn_infeasible_reason(X_all, y_all, target_class, k_neighbors=None):

    return _adasyn_plan(X_all, y_all, target_class, k_neighbors)[0]


def adasyn_generate(X_all, y_all, target_class, n, rng, k_neighbors=None):
    """ADASYN with an exact sample count (see the notes above)."""

    reason, ratios = _adasyn_plan(X_all, y_all, target_class, k_neighbors)

    _require_feasible("ADASYN", target_class, reason)

    X_c = X_all[y_all == target_class]

    k = _smote_k(len(X_c), k_neighbors or config.ADASYN_K_NEIGHBORS)

    Z_c = X_c / _feature_scale(X_all)

    base_idx = rng.choice(
        len(X_c),
        size=n,
        replace=True,
        p=ratios / ratios.sum()
    )

    return _interpolate(X_c, Z_c, base_idx, k, rng)


# ---------------------------------------------------------------------------
# Gaussian augmentation
# ---------------------------------------------------------------------------

def _noise_scale(noise_scale):

    scale = config.GAUSSIAN_NOISE_SCALE if noise_scale is None else noise_scale

    if not scale > 0:

        # scale 0 would silently turn Gaussian into ROS, so refuse it.
        raise ValueError(f"noise_scale must be positive, got {scale}")

    return float(scale)


def _gaussian_reason(X_c):

    if len(X_c) < 2:

        return (
            "needs at least 2 rows in the class to estimate its spread"
            if len(X_c) else "the class has no training rows"
        )

    if not X_c.std(axis=0).any():

        return "every feature is constant inside the class (no spread)"

    return None


def gaussian_infeasible_reason(X_all, y_all, target_class, noise_scale=None):

    _noise_scale(noise_scale)

    return _gaussian_reason(X_all[y_all == target_class])


def gaussian_generate(X_all, y_all, target_class, n, rng, noise_scale=None):
    """Copy ``n`` random class rows and add Gaussian noise to every feature.

    The noise standard deviation of a feature is
    ``noise_scale * (std of that feature inside the class)``. A feature that is
    constant inside the class therefore receives no noise.
    """

    scale = _noise_scale(noise_scale)

    X_c = X_all[y_all == target_class]

    _require_feasible("Gaussian", target_class, _gaussian_reason(X_c))

    spread = scale * np.asarray(X_c, dtype=float).std(axis=0)

    base_idx = rng.integers(0, len(X_c), size=n)

    noise = rng.standard_normal((n, X_c.shape[1])) * spread

    return X_c[base_idx] + noise
