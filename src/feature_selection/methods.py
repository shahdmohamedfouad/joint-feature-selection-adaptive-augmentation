"""Feature-ranking methods used by the Mutual Information and RFE baselines.

Both functions return a *ranking*: an integer array of feature indices, best
feature first. A ranking can be cut at any k to get a nested top-k subset
(see ``selector.top_k_mask``), so a method only has to run once per dataset
and seed, however many values of k are compared.

Both methods must be given TRAINING data only. They never see validation or
test rows, so they cannot leak information from them.
"""

import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif

from configs import config


def mutual_information_scores(X, y, random_state=None):
    """Mutual information between each feature and the class label (F,)."""

    return mutual_info_classif(X, y, random_state=random_state)


def rank_by_mutual_information(X, y, random_state=None):
    """Features sorted by decreasing mutual information with the label.

    Ties keep their original column order (stable sort), so the ranking is
    deterministic for a fixed ``random_state``.
    """

    scores = mutual_information_scores(X, y, random_state)

    return np.argsort(-scores, kind="stable")


def rank_by_rfe(
    X,
    y,
    random_state=None,
    n_estimators=None,
    min_features=None,
    step=1
):
    """Features sorted by Recursive Feature Elimination (best first).

    RFE repeatedly fits a Random Forest and drops the least important
    feature(s). It is run ONCE, down to ``min_features``, and the order in
    which features were eliminated gives a full ranking: the features that
    survive to the end come first, the first one eliminated comes last. Taking
    the top k of this ranking equals what RFE would have kept if asked for
    exactly k features (when ``step`` is 1), so one run serves every k.

    The surviving ``min_features`` features share rank 1 and are kept in
    column order; every candidate k is at least ``min_features``, so that tie
    never matters.
    """

    n_features = X.shape[1]

    n_estimators = config.N_ESTIMATORS if n_estimators is None else n_estimators

    min_features = config.MIN_FEATURES if min_features is None else min_features

    min_features = min(max(1, min_features), n_features)

    estimator = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=1
    )

    selector = RFE(
        estimator=estimator,
        n_features_to_select=min_features,
        step=step
    )

    selector.fit(X, y)

    return np.argsort(selector.ranking_, kind="stable")
