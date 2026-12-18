"""State builders for the two agents (spec section 3).

``build_states(env, shap_scores=None, weak_region_scores=None)`` is called by
``FeatureAugmentationEnv._get_states()`` after every reset and step. It reads
the classifier feedback that the environment has just computed and turns it
into one flat observation vector per agent.

Observation layout (blocks are concatenated in exactly this order):

Feature agent, size ``2F + F*C + C``
    1. feature mask          (F)    1 = selected, 0 = excluded
    2. SHAP importance       (F*C)  matrix (F, C) flattened feature-major
    3. mean |correlation|    (F)    mean |Pearson r| with the other features
    4. per-class F1          (C)    validation F1 in class order

Augmentation agent, size ``4C + 1``
    1. class counts          (C)    class count / current training size
    2. class errors          (C)    1 - validation recall per true class
    3. uncertainty           (C)    mean(1 - max predicted prob) per true class
    4. weak-region scores    (C)    from the XAI module, already in [0, 1]
    5. budget ratio          (1)    remaining budget / initial budget

All values are finite ``float32`` in [0, 1], matching ``env.observation_space``.

Design notes
------------
* Every block is built by its own small function so each one can be unit
  tested alone and so a later phase can change one block (for example the
  "No-XAI-state" ablation in Phase 3 just passes ``None`` for the XAI inputs).
* XAI inputs are optional. ``None`` becomes zeros, which the spec allows for
  component tests only; the integrated system must pass real values.
* Bad *shapes* raise ``ValueError`` (that is a bug in the caller and should be
  loud). Bad *values* (NaN/inf, tiny float overshoot) are sanitised, because
  the spec asks us to handle undefined values safely.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------

def feature_state_dim(n_features, n_classes):
    """Size of the feature agent observation: 2F + F*C + C."""

    return 2 * n_features + n_features * n_classes + n_classes


def augmentation_state_dim(n_classes):
    """Size of the augmentation agent observation: 4C + 1."""

    return 4 * n_classes + 1


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _clean(values):
    """Return a float array with NaN / +-inf replaced by 0."""

    return np.nan_to_num(
        np.asarray(values, dtype=float),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )


def _unit(values):
    """Clean a block and clip it into [0, 1]."""

    return np.clip(_clean(values), 0.0, 1.0)


def _safe_divide(numerator, denominator):
    """numerator / denominator, or 0.0 when the denominator is 0."""

    if denominator == 0:
        return 0.0

    return float(numerator) / float(denominator)


def _per_class_mean(values, y_true, classes):
    """Mean of ``values`` over the rows of each true class.

    A class with no rows gets 0 instead of NaN (zero-denominator rule).
    """

    result = np.zeros(len(classes), dtype=float)

    for i, c in enumerate(classes):

        in_class = (y_true == c)

        if in_class.any():

            result[i] = float(np.mean(values[in_class]))

    return result


# ---------------------------------------------------------------------------
# Feature agent blocks
# ---------------------------------------------------------------------------

def mean_abs_correlation(X):
    """Mean |Pearson correlation| of each feature with all *other* features.

    * The diagonal (self-correlation) is excluded.
    * Undefined correlations (constant column -> NaN) count as 0.
    * Result has shape (F,) and lies in [0, 1].
    """

    X = np.asarray(X, dtype=float)

    n_features = X.shape[1]

    if n_features < 2 or X.shape[0] < 2:

        return np.zeros(n_features, dtype=float)

    # A constant column makes corrcoef divide by zero; the NaN it produces is
    # handled below, so the warning is just noise.
    with np.errstate(divide="ignore", invalid="ignore"):

        corr = np.corrcoef(X, rowvar=False)

    corr = np.abs(_clean(corr))

    np.fill_diagonal(corr, 0.0)

    return np.clip(corr.sum(axis=1) / (n_features - 1), 0.0, 1.0)


def normalise_shap(shap_scores, feature_mask, n_features, n_classes):
    """Turn raw SHAP importances into the SHAP block of the feature state.

    Steps (spec section 3):
      1. ``None`` -> zeros.
      2. Take absolute values (the block is *mean absolute* importance).
      3. Zero the rows of excluded features.
      4. Divide by the global maximum; if the maximum is 0 the block stays 0.

    Returns an (F, C) array in [0, 1]. The caller flattens it feature-major.
    """

    if shap_scores is None:

        return np.zeros((n_features, n_classes), dtype=float)

    scores = np.asarray(shap_scores, dtype=float)

    if scores.shape != (n_features, n_classes):

        raise ValueError(
            "SHAP scores must have shape "
            f"({n_features}, {n_classes}), got {scores.shape}"
        )

    scores = np.abs(_clean(scores))

    # Excluded features must contribute nothing, even if the XAI module
    # forgot to zero them. We do this *before* normalising so the global
    # maximum is taken over features the agent can actually see.
    scores = scores * np.asarray(feature_mask, dtype=float)[:, None]

    maximum = scores.max() if scores.size else 0.0

    if maximum <= 0.0:

        return np.zeros_like(scores)

    return scores / maximum


def build_feature_state(env, shap_scores=None):
    """Feature agent observation, size ``2F + F*C + C``."""

    n_features = env.n_features

    n_classes = env.n_classes

    mask = env.feature_mask.astype(float)

    shap_block = normalise_shap(
        shap_scores,
        env.feature_mask,
        n_features,
        n_classes
    )

    # Correlation is computed on the ORIGINAL training data (spec), which never
    # changes during a run, so compute it once and keep it on the environment.
    corr = getattr(env, "_state_corr_cache", None)

    if corr is None or corr.shape[0] != n_features:

        corr = mean_abs_correlation(env.X_train_original)

        env._state_corr_cache = corr

    return np.concatenate([
        mask,                           # F
        shap_block.reshape(-1),         # F*C, feature-major (row by row)
        corr,                           # F
        _unit(env.per_class_f1)         # C
    ])


# ---------------------------------------------------------------------------
# Augmentation agent blocks
# ---------------------------------------------------------------------------

def class_count_fractions(y_train, classes):
    """Current class count divided by current training-set size."""

    total = len(y_train)

    return np.array(
        [_safe_divide(np.sum(y_train == c), total) for c in classes],
        dtype=float
    )


def class_error_rates(y_true, y_pred, classes):
    """1 - recall for each true class on the validation set."""

    errors = np.zeros(len(classes), dtype=float)

    for i, c in enumerate(classes):

        in_class = (y_true == c)

        if in_class.any():

            errors[i] = 1.0 - float(np.mean(y_pred[in_class] == c))

    return errors


def class_uncertainty(y_true, probabilities, classes):
    """Mean ``1 - max(predicted probability)`` for each true class."""

    uncertainty = 1.0 - np.max(probabilities, axis=1)

    return _per_class_mean(uncertainty, y_true, classes)


def build_augmentation_state(env, weak_region_scores=None):
    """Augmentation agent observation, size ``4C + 1``."""

    n_classes = env.n_classes

    if env.y_prob.shape[1] != n_classes:

        raise ValueError(
            "Predicted probabilities must have one column per class"
        )

    if weak_region_scores is None:

        weak = np.zeros(n_classes, dtype=float)

    else:

        weak = np.asarray(weak_region_scores, dtype=float)

        if weak.shape != (n_classes,):

            raise ValueError(
                f"Weak-region scores must have shape ({n_classes},), "
                f"got {weak.shape}"
            )

    budget_ratio = _safe_divide(
        env.remaining_budget,
        env.initial_budget
    )

    return np.concatenate([
        class_count_fractions(env.y_train, env.classes),            # C
        class_error_rates(env.y_val, env.y_pred, env.classes),      # C
        class_uncertainty(env.y_val, env.y_prob, env.classes),      # C
        _unit(weak),                                                # C
        [budget_ratio]                                              # 1
    ])


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_states(env, shap_scores=None, weak_region_scores=None):
    """Return ``{"feature_agent": ..., "augmentation_agent": ...}``.

    ``shap_scores``       (F, C) mean |SHAP| per feature and class, or None.
    ``weak_region_scores`` (C,)  class weakness in [0, 1], or None.

    The environment must already have trained its classifier (reset() does
    this before asking for states), because the blocks read ``per_class_f1``,
    ``y_pred`` and ``y_prob``.
    """

    feature_state = build_feature_state(env, shap_scores)

    augmentation_state = build_augmentation_state(
        env,
        weak_region_scores
    )

    # Final guard: clip to the observation bounds and cast to float32.
    return {
        "feature_agent": _unit(feature_state).astype(np.float32),
        "augmentation_agent": _unit(augmentation_state).astype(np.float32)
    }


# ---------------------------------------------------------------------------
# Layouts: the name and position of every block of each state vector
# ---------------------------------------------------------------------------
#
# Other components (the agents, the XAI module, the Phase 3 "No-XAI-state"
# ablation) need to find a block inside a state vector without counting
# indices by hand. A layout maps each block name to a ``slice`` of the vector.
# The order and sizes below mirror ``build_feature_state`` and
# ``build_augmentation_state`` exactly; tests check that they never drift.

FEATURE_STATE_BLOCKS = ("mask", "shap", "correlation", "class_f1")

AUGMENTATION_STATE_BLOCKS = (
    "class_counts", "class_errors", "uncertainty", "weak_region",
    "budget_ratio"
)

# Blocks whose content comes from the XAI module. Removing them gives the
# "No-XAI-state" ablation (Phase 3, Member 2).
XAI_BLOCKS = {
    "feature_agent": ("shap",),
    "augmentation_agent": ("weak_region",),
}


def _layout(names, sizes):

    layout, start = {}, 0

    for name, size in zip(names, sizes):

        layout[name] = slice(start, start + size)

        start += size

    return layout


def feature_state_layout(n_features, n_classes):
    """``{block name: slice}`` for the feature agent state (see module doc)."""

    return _layout(
        FEATURE_STATE_BLOCKS,
        (n_features, n_features * n_classes, n_features, n_classes)
    )


def augmentation_state_layout(n_classes):
    """``{block name: slice}`` for the augmentation agent state."""

    return _layout(
        AUGMENTATION_STATE_BLOCKS,
        (n_classes, n_classes, n_classes, n_classes, 1)
    )


def layout_size(layout):
    """Total length of the vector described by ``layout``."""

    return max(block.stop for block in layout.values())


def _block_selector(layout, blocks):
    """Boolean array over the vector: True for the entries of ``blocks``."""

    unknown = [b for b in blocks if b not in layout]

    if unknown:

        raise ValueError(
            f"Unknown state block(s) {unknown}; available: {list(layout)}"
        )

    selected = np.zeros(layout_size(layout), dtype=bool)

    for block in blocks:

        selected[layout[block]] = True

    return selected


def remove_blocks(state, layout, blocks):
    """Delete ``blocks`` from the state: the result is SHORTER.

    Works on one state ``(dim,)`` or a batch ``(n, dim)``. The remaining
    blocks keep their order.
    """

    return np.asarray(state)[..., ~_block_selector(layout, blocks)]


def zero_blocks(state, layout, blocks):
    """Copy of the state with ``blocks`` set to 0: the size is UNCHANGED."""

    result = np.array(state, copy=True)

    result[..., _block_selector(layout, blocks)] = 0

    return result
