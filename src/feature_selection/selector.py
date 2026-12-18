"""Helpers that turn a feature ranking into masks and a choice of k.

A "mask" is a boolean array of length F (True = feature kept), the same
convention as ``FeatureAugmentationEnv.feature_mask``.
"""

import math

import numpy as np

from configs import config
from src.feature_selection.methods import (
    rank_by_mutual_information,
    rank_by_rfe,
)


SELECTOR_METHODS = ("MI", "RFE")


def rank_features(method, X, y, random_state=None, n_estimators=None):
    """Rank the features of (X, y) with ``"MI"`` or ``"RFE"``."""

    if method == "MI":

        return rank_by_mutual_information(X, y, random_state)

    if method == "RFE":

        return rank_by_rfe(
            X, y, random_state=random_state, n_estimators=n_estimators
        )

    raise ValueError(
        f"Unknown selector {method!r}. Supported: {list(SELECTOR_METHODS)}"
    )


def top_k_mask(order, k, n_features):
    """Boolean mask that keeps the first ``k`` features of the ranking."""

    if not 1 <= k <= n_features:

        raise ValueError(f"k must be in [1, {n_features}], got {k}")

    mask = np.zeros(n_features, dtype=bool)

    mask[np.asarray(order)[:k]] = True

    return mask


def candidate_ks(n_features, min_features=None, fractions=None):
    """Feature counts to compare: ceil(fraction * F), at least the minimum.

    For F = 30 and fractions (0.25, 0.5, 0.75) this gives [8, 15, 23]. The
    result is sorted, has no duplicates and never exceeds F.
    """

    min_features = config.MIN_FEATURES if min_features is None else min_features

    fractions = config.BASELINE_K_FRACTIONS if fractions is None else fractions

    ks = {
        min(n_features, max(min_features, math.ceil(f * n_features)))
        for f in fractions
    }

    return sorted(ks)


def choose_k(scores_by_k):
    """k with the highest validation score; ties go to the SMALLER k.

    Preferring fewer features on a tie matches the project's goal of compact
    feature sets.
    """

    best_k, best_score = None, -np.inf

    for k in sorted(scores_by_k):

        if scores_by_k[k] > best_score:

            best_k, best_score = k, scores_by_k[k]

    return best_k
