"""
Shared reward function (Member 5).

Implements the Reward Contract in docs/spec.md, Section 5:

    reward = current_f1 - previous_f1
             - feature_penalty
             - sample_penalty
             - redundancy_penalty
             - time_penalty

    calculate_reward(previous_f1, current_f1, selected_features,
                     total_features, synthetic_count, total_budget,
                     redundancy_score, training_time) -> float

    redundancy_fn(X_original, X_added_all) -> float

Both agents receive the same scalar every step.

Penalty definitions (every term is in [0, weight]):

    feature_penalty    = W_FEATURE    * selected_features / total_features
    sample_penalty     = W_SAMPLE     * synthetic_count / total_budget
    redundancy_penalty = W_REDUNDANCY * redundancy_score
    time_penalty       = W_TIME       * min(training_time / TIME_SCALE, 1)

- F1 values are validation Macro-F1 in [0, 1].
- synthetic_count is cumulative added rows (ROS duplicates included),
  total_budget is the initial global budget.
- redundancy_score in [0, 1] measures how close synthetic rows are to
  existing original rows (1 = exact duplicates, 0 = no redundancy).
- Zero denominators give a zero penalty.

Weights are read from configs/config.py (REWARD_WEIGHTS, REWARD_TIME_SCALE)
when present, otherwise the defaults below are used.

Weight calibration (per-step weights = 0.001):
    the F1 term is a difference, so over an episode it sums to the net
    F1 improvement (typically 0.01-0.05). The penalties are levels and
    are paid again at every remaining step, so over a 20-step episode
    they add up to about 20 x weight. With weight 0.02 the summed
    penalties (~0.2-0.3) swamped any F1 gain and an augmentation that
    improved Pima F1 by +0.009 still lowered the episode return.
    With 0.001 the summed penalties stay around 0.005-0.015: F1 drives
    learning and the penalties act as tie-breakers that prefer fewer
    features, fewer and less redundant synthetic rows.

Why W_TIME defaults to 0:
    classifier fit time depends on the machine and on background load,
    so a time term makes the reward non-reproducible across seeds and
    team members. Runtime is still reported as an evaluation metric,
    and the sample penalty already discourages larger training sets.
    Set W_TIME > 0 in the config to enable it.
"""

import numpy as np

from sklearn.neighbors import NearestNeighbors

try:
    from configs import config as _config
except ImportError:  # pragma: no cover
    _config = None


# ---------------------------------------------------------------
# Weights
# ---------------------------------------------------------------

DEFAULT_WEIGHTS = {
    "feature": 0.001,
    "sample": 0.001,
    "redundancy": 0.001,
    "time": 0.0,
}

DEFAULT_TIME_SCALE = 1.0  # seconds


def get_weights():
    """Return reward weights (config overrides defaults)."""

    weights = dict(DEFAULT_WEIGHTS)

    if _config is not None and hasattr(_config, "REWARD_WEIGHTS"):
        weights.update(_config.REWARD_WEIGHTS)

    for name, value in weights.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(
                f"Reward weight '{name}' must be finite and >= 0."
            )

    return weights


def get_time_scale():
    scale = DEFAULT_TIME_SCALE

    if _config is not None and hasattr(_config, "REWARD_TIME_SCALE"):
        scale = float(_config.REWARD_TIME_SCALE)

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("REWARD_TIME_SCALE must be finite and > 0.")

    return scale


def _safe_ratio(numerator, denominator):
    if denominator is None or denominator <= 0:
        return 0.0

    return float(np.clip(numerator / denominator, 0.0, 1.0))


# ---------------------------------------------------------------
# Redundancy
# ---------------------------------------------------------------

_reference_cache = {}


def _reference_distance(X_original, max_reference_rows=20000):
    """
    Typical spacing of the original training data: the median distance
    from each original row to its nearest *other* original row.
    Cached because the original training data never changes in a run.
    For very large datasets (> max_reference_rows), deterministically
    subsamples rows so nearest-neighbor queries remain tractable.
    """

    key = (id(X_original), X_original.shape,
           float(X_original[0].sum()), float(X_original[-1].sum()))

    if key in _reference_cache:
        return _reference_cache[key]

    X_ref = X_original
    n_jobs = 1
    if len(X_original) > max_reference_rows:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(X_original), size=max_reference_rows, replace=False))
        X_ref = X_original[idx]
        n_jobs = -1

    nn = NearestNeighbors(n_neighbors=2, n_jobs=n_jobs).fit(X_ref)
    distances, _ = nn.kneighbors(X_ref)
    nearest_other = distances[:, 1]

    positive = nearest_other[nearest_other > 0]
    reference = float(np.median(positive)) if len(positive) else 0.0

    if len(_reference_cache) > 32:
        _reference_cache.clear()

    _reference_cache[key] = reference

    return reference


def redundancy_fn(X_original, X_added_all):
    """
    Redundancy of synthetic rows with respect to the original training data.

    For every synthetic row, d = distance to its nearest original row,
    compared with the typical nearest-neighbour spacing r of the original
    data:

        row_score  = max(0, 1 - d / r)     (1 = exact duplicate,
                                             0 = at least r away)
        redundancy = mean(row_score)        in [0, 1]

    ROS duplicates score 1, very small Gaussian noise scores close to 1,
    SMOTE / ADASYN interpolations score in between.

    Computed on training data only. Returns 0.0 when nothing was added.
    """

    if X_added_all is None:
        return 0.0

    X_added_all = np.asarray(X_added_all, dtype=float)

    if X_added_all.size == 0:
        return 0.0

    X_original = np.asarray(X_original, dtype=float)

    if X_added_all.ndim != 2 or X_original.ndim != 2:
        raise ValueError("redundancy_fn expects 2-D arrays.")

    if X_added_all.shape[1] != X_original.shape[1]:
        raise ValueError(
            "Synthetic rows must have the same number of columns as the "
            "original training data."
        )

    if len(X_original) < 2:
        return 0.0

    reference = _reference_distance(X_original)

    X_ref = X_original
    n_jobs = 1
    if len(X_original) > 20000:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(X_original), size=20000, replace=False))
        X_ref = X_original[idx]
        n_jobs = -1

    nn = NearestNeighbors(n_neighbors=1, n_jobs=n_jobs).fit(X_ref)
    distances, _ = nn.kneighbors(X_added_all)
    distances = distances[:, 0]

    if reference <= 0:
        # Degenerate data (all original rows identical):
        # only exact duplicates count as redundant.
        row_scores = (distances == 0).astype(float)
    else:
        row_scores = np.clip(1.0 - distances / reference, 0.0, 1.0)

    score = float(np.mean(row_scores))

    return score if np.isfinite(score) else 0.0


# ---------------------------------------------------------------
# Reward
# ---------------------------------------------------------------

def reward_components(
    previous_f1,
    current_f1,
    selected_features,
    total_features,
    synthetic_count,
    total_budget,
    redundancy_score,
    training_time,
):
    """Return every reward term (useful for logging) plus the total."""

    weights = get_weights()

    f1_delta = float(current_f1) - float(previous_f1)

    feature_penalty = weights["feature"] * _safe_ratio(
        selected_features, total_features
    )

    sample_penalty = weights["sample"] * _safe_ratio(
        synthetic_count, total_budget
    )

    redundancy = float(redundancy_score) if redundancy_score else 0.0
    redundancy = float(np.clip(redundancy, 0.0, 1.0)) \
        if np.isfinite(redundancy) else 0.0

    redundancy_penalty = weights["redundancy"] * redundancy

    time_value = float(training_time) if training_time else 0.0
    time_value = time_value if np.isfinite(time_value) else 0.0

    time_penalty = weights["time"] * min(
        max(time_value, 0.0) / get_time_scale(), 1.0
    )

    reward = (
        f1_delta
        - feature_penalty
        - sample_penalty
        - redundancy_penalty
        - time_penalty
    )

    if not np.isfinite(reward):
        raise ValueError("Reward must be finite.")

    return {
        "reward": float(reward),
        "f1_delta": float(f1_delta),
        "feature_penalty": float(feature_penalty),
        "sample_penalty": float(sample_penalty),
        "redundancy_penalty": float(redundancy_penalty),
        "time_penalty": float(time_penalty),
        "redundancy_score": float(redundancy),
    }


def calculate_reward(
    previous_f1,
    current_f1,
    selected_features,
    total_features,
    synthetic_count,
    total_budget,
    redundancy_score,
    training_time,
):
    """Shared reward for both agents (finite float)."""

    return reward_components(
        previous_f1,
        current_f1,
        selected_features,
        total_features,
        synthetic_count,
        total_budget,
        redundancy_score,
        training_time,
    )["reward"]