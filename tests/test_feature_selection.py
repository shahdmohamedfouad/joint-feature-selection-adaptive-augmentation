"""Unit tests for src/feature_selection (MI / RFE rankings and k helpers).

Run with either:
    python -m tests.test_feature_selection
    python -m pytest tests/test_feature_selection.py
"""

import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

from src.feature_selection.methods import (
    mutual_information_scores,
    rank_by_mutual_information,
    rank_by_rfe,
)
from src.feature_selection.selector import (
    SELECTOR_METHODS,
    candidate_ks,
    choose_k,
    rank_features,
    top_k_mask,
)


def expect(exception_type, function, *args, **kwargs):

    try:

        function(*args, **kwargs)

    except exception_type as error:

        return error

    raise AssertionError(f"{exception_type.__name__} was not raised")


def informative_data(seed=0):
    """8 features; only columns 0 and 3 carry the label, the rest are noise."""

    rng = np.random.default_rng(seed)

    y = rng.integers(0, 2, size=400)

    X = rng.normal(size=(400, 8))

    X[:, 0] = y * 2.0 + rng.normal(0, 0.3, size=400)
    X[:, 3] = y * 1.5 + rng.normal(0, 0.5, size=400)

    return X, y


# ---------------------------------------------------------------------------
# Rankings
# ---------------------------------------------------------------------------

def test_rankings_are_permutations_of_the_features():

    X, y = informative_data()

    for method in SELECTOR_METHODS:

        order = rank_features(method, X, y, random_state=0, n_estimators=20)

        assert sorted(order.tolist()) == list(range(8)), method


def test_informative_features_rank_first():

    X, y = informative_data()

    for method in SELECTOR_METHODS:

        order = rank_features(method, X, y, random_state=0, n_estimators=30)

        assert set(order[:2].tolist()) == {0, 3}, (method, order)


def test_mutual_information_order_matches_its_scores():

    X, y = informative_data()

    scores = mutual_information_scores(X, y, random_state=0)

    order = rank_by_mutual_information(X, y, random_state=0)

    assert np.all(np.diff(scores[order]) <= 0)       # non-increasing


def test_rankings_are_deterministic_for_a_fixed_seed():

    X, y = informative_data()

    for method in SELECTOR_METHODS:

        a = rank_features(method, X, y, 5, 20)
        b = rank_features(method, X, y, 5, 20)

        assert np.array_equal(a, b), method


def test_rfe_ranking_matches_sklearn_rfe_for_each_k():
    """One elimination run must reproduce RFE(n_features_to_select=k)."""

    X, y = informative_data()

    order = rank_by_rfe(X, y, random_state=1, n_estimators=20, min_features=2)

    for k in (2, 3, 5, 7):

        reference = RFE(
            RandomForestClassifier(n_estimators=20, random_state=1, n_jobs=1),
            n_features_to_select=k,
            step=1
        ).fit(X, y)

        assert set(order[:k].tolist()) == set(
            np.flatnonzero(reference.support_).tolist()
        ), k


def test_rfe_min_features_is_clamped_to_the_feature_count():

    X, y = informative_data()

    order = rank_by_rfe(X[:, :3], y, random_state=0, n_estimators=10,
                        min_features=50)

    assert sorted(order.tolist()) == [0, 1, 2]


def test_unknown_selector_is_an_error():

    X, y = informative_data()

    expect(ValueError, rank_features, "PCA", X, y)


# ---------------------------------------------------------------------------
# Masks and k
# ---------------------------------------------------------------------------

def test_top_k_mask():

    order = np.array([4, 1, 0, 3, 2])

    mask = top_k_mask(order, 2, 5)

    assert mask.dtype == bool
    assert mask.tolist() == [False, True, False, False, True]

    assert top_k_mask(order, 5, 5).all()

    expect(ValueError, top_k_mask, order, 0, 5)
    expect(ValueError, top_k_mask, order, 6, 5)


def test_top_k_masks_are_nested():

    order = np.random.default_rng(0).permutation(10)

    previous = np.zeros(10, dtype=bool)

    for k in range(1, 11):

        mask = top_k_mask(order, k, 10)

        assert mask.sum() == k
        assert np.all(mask[previous])               # earlier choices are kept

        previous = mask


def test_candidate_ks():

    assert candidate_ks(30) == [8, 15, 23]          # ceil(7.5), 15, ceil(22.5)
    assert candidate_ks(8) == [2, 4, 6]
    assert candidate_ks(2) == [2]                    # never below min_features
    assert candidate_ks(3, min_features=2) == [2, 3]

    ks = candidate_ks(100, fractions=(0.1, 0.1, 0.5))

    assert ks == [10, 50]                            # sorted, no duplicates
    assert max(candidate_ks(5, fractions=(2.0,))) == 5   # never exceeds F


def test_choose_k_prefers_the_best_score_then_the_smaller_k():

    assert choose_k({8: 0.90, 15: 0.95, 23: 0.93}) == 15
    assert choose_k({8: 0.95, 15: 0.95, 23: 0.95}) == 8
    assert choose_k({23: 0.95, 8: 0.90, 15: 0.95}) == 15   # order-independent


# ---------------------------------------------------------------------------
# Script runner (the project's tests are normally run with ``python -m``)
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    tests = [
        (name, fn) for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]

    for name, fn in tests:

        fn()

        print(f"PASS  {name}")

    print(f"\nAll {len(tests)} feature-selection tests passed!")
