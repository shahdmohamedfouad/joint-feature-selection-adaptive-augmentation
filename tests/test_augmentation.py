"""Unit tests for the augmentation toolbox (src/augmentation).

Run with either:
    python -m tests.test_augmentation
    python -m pytest tests/test_augmentation.py
"""

import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.augmentation import (
    SUPPORTED_METHODS,
    AugmentationError,
    InfeasibleAugmentationError,
    UnknownMethodError,
    augment,
    can_augment,
    infeasible_reason,
)
from src.augmentation import sampler, strategies


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def expect(exception_type, function, *args, **kwargs):
    """Assert that ``function`` raises ``exception_type`` (returns the error)."""

    try:

        function(*args, **kwargs)

    except exception_type as error:

        return error

    raise AssertionError(f"{exception_type.__name__} was not raised")


def breast_cancer(read_only=True):

    X, y = load_breast_cancer(return_X_y=True)

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if read_only:

        X_train.setflags(write=False)
        y_train.setflags(write=False)

    return X_train, y_train


def two_clusters():
    """Class 1 has a 'safe' far cluster A and a 'hard' cluster B inside class 0.

    Rows 0..199   class 0 around (0, 0)
    Rows 200..219 class 1, cluster A around (20, 20)   (no class-0 neighbours)
    Rows 220..224 class 1, cluster B around (0, 0)     (surrounded by class 0)
    """

    rng = np.random.default_rng(0)

    X = np.vstack([
        rng.normal(0, 1, (200, 2)),
        rng.normal(20, 0.5, (20, 2)),
        rng.normal(0, 0.3, (5, 2)),
    ])

    y = np.array([0] * 200 + [1] * 25)

    return X, y


# ---------------------------------------------------------------------------
# Output contract (all methods)
# ---------------------------------------------------------------------------

def test_supported_methods_match_the_spec_order():

    assert SUPPORTED_METHODS == ("SMOTE", "ADASYN", "ROS", "Gaussian")


def test_exact_count_shape_labels_for_every_method():

    X, y = breast_cancer()

    for method in SUPPORTED_METHODS:

        for target in (0, 1):

            # includes n = 1 and n much larger than the class itself
            for n in (1, 2, 6, 23, 500):

                rng = np.random.default_rng(1)

                assert can_augment(X, y, target, method, n)

                X_new, y_new = augment(X, y, target, method, n, rng)

                assert X_new.shape == (n, X.shape[1]), (method, target, n)
                assert y_new.shape == (n,)
                assert np.all(y_new == target)
                assert y_new.dtype == y.dtype
                assert np.all(np.isfinite(X_new))


def test_inputs_are_not_modified():

    X, y = breast_cancer(read_only=False)

    X_copy, y_copy = X.copy(), y.copy()

    for method in SUPPORTED_METHODS:

        augment(X, y, 0, method, 20, np.random.default_rng(0))

    assert np.array_equal(X, X_copy)
    assert np.array_equal(y, y_copy)


def test_same_seed_is_reproducible_and_different_seed_differs():

    X, y = breast_cancer()

    for method in ("SMOTE", "ADASYN", "Gaussian"):

        a, _ = augment(X, y, 0, method, 30, np.random.default_rng(7))
        b, _ = augment(X, y, 0, method, 30, np.random.default_rng(7))
        c, _ = augment(X, y, 0, method, 30, np.random.default_rng(8))

        assert np.array_equal(a, b), method
        assert not np.array_equal(a, c), method


def test_integer_features_are_returned_as_float():

    X = np.array([[0, 0], [1, 1], [2, 2], [10, 10], [11, 11], [12, 12]])

    y = np.array([0, 0, 0, 1, 1, 1])

    for method in ("ROS", "SMOTE", "Gaussian"):

        X_new, _ = augment(X, y, 1, method, 4, np.random.default_rng(0))

        assert X_new.dtype == float


# ---------------------------------------------------------------------------
# Method behaviour
# ---------------------------------------------------------------------------

def test_ros_rows_are_exact_copies_of_class_rows():

    X, y = breast_cancer()

    X_new, _ = augment(X, y, 0, "ROS", 50, np.random.default_rng(0))

    originals = {tuple(row) for row in X[y == 0]}

    assert all(tuple(row) in originals for row in X_new)


def test_smote_points_lie_inside_the_class_bounding_box():

    X, y = breast_cancer()

    X_new, _ = augment(X, y, 0, "SMOTE", 300, np.random.default_rng(0))

    X_c = X[y == 0]

    assert np.all(X_new >= X_c.min(axis=0) - 1e-9)
    assert np.all(X_new <= X_c.max(axis=0) + 1e-9)

    # They are interpolations, not copies.
    originals = {tuple(row) for row in X_c}

    assert not all(tuple(row) in originals for row in X_new)


def test_smote_on_a_two_row_class_stays_on_the_segment():
    """With 2 rows k drops to 1 and every sample is a + t (b - a), t in [0,1]."""

    a, b = np.array([0.0, 0.0, 5.0]), np.array([4.0, 2.0, 1.0])

    X = np.vstack([a, b, np.random.default_rng(0).normal(50, 1, (10, 3))])

    y = np.array([1, 1] + [0] * 10)

    X_new, _ = augment(X, y, 1, "SMOTE", 200, np.random.default_rng(0))

    t = (X_new - a) / (b - a)

    assert np.allclose(t, t[:, [0]])                 # same t for every feature
    assert np.all((t[:, 0] >= 0) & (t[:, 0] <= 1))


def test_gaussian_noise_has_the_configured_spread():

    # Class 1: two rows that differ only in feature 0 (std 1); feature 1 is
    # constant inside the class and so must receive no noise at all.
    X = np.array([[0.0, 3.0], [2.0, 3.0], [9.0, 0.0], [9.5, 1.0]])

    y = np.array([1, 1, 0, 0])

    X_new, _ = augment(
        X, y, 1, "Gaussian", 20000, np.random.default_rng(0)
    )

    assert np.all(X_new[:, 1] == 3.0)

    # Signed deviation from the nearest of the two source values (0 or 2).
    # (Signed, not absolute: |N(0, s)| has a smaller std than s.)
    source = np.where(np.abs(X_new[:, 0]) < np.abs(X_new[:, 0] - 2.0), 0.0, 2.0)

    residual = X_new[:, 0] - source

    expected = 0.1 * 1.0                             # noise_scale * class std

    assert abs(residual.std() - expected) < 0.005
    assert abs(residual.mean()) < 0.005


def test_gaussian_custom_noise_scale_and_invalid_scale():

    X, y = breast_cancer()

    small = strategies.gaussian_generate(
        X, y, 0, 200, np.random.default_rng(0), noise_scale=0.01
    )

    large = strategies.gaussian_generate(
        X, y, 0, 200, np.random.default_rng(0), noise_scale=1.0
    )

    assert np.abs(large - small).mean() > 0

    # Scale 0 would make Gaussian identical to ROS, so it is refused.
    expect(ValueError, strategies.gaussian_generate, X, y, 0, 5,
           np.random.default_rng(0), noise_scale=0.0)


def test_adasyn_concentrates_on_the_hard_region_unlike_smote():
    """Cluster B (rows near class 0) is the only 'hard' region of class 1."""

    X, y = two_clusters()

    X.setflags(write=False)
    y.setflags(write=False)

    adasyn, _ = augment(X, y, 1, "ADASYN", 400, np.random.default_rng(0))
    smote, _ = augment(X, y, 1, "SMOTE", 400, np.random.default_rng(0))

    near_hard_adasyn = np.mean(adasyn[:, 0] < 10)
    near_hard_smote = np.mean(smote[:, 0] < 10)

    assert near_hard_adasyn > 0.75
    assert near_hard_smote < 0.5


def test_adasyn_density_ratios_hand_computed():
    """Class 1 = {0, 1}; class 0 = {10, 11, 12}; k = 2.

    Row 0: nearest two rows are 1 (class 1) and 10 (class 0)  -> ratio 1/2
    Row 1: nearest two rows are 0 (class 1) and 10 (class 0)  -> ratio 1/2
    """

    X = np.array([[0.0], [1.0], [10.0], [11.0], [12.0]])

    y = np.array([1, 1, 0, 0, 0])

    ratios = strategies._compute_density_ratios(X, y, 1, k=2)

    assert np.allclose(ratios, [0.5, 0.5])

    # Chunked computation must equal the one-shot result.
    X2, y2 = breast_cancer(read_only=False)

    assert np.allclose(
        strategies._compute_density_ratios(X2, y2, 0, 5, chunk=7),
        strategies._compute_density_ratios(X2, y2, 0, 5, chunk=1000)
    )


def test_adasyn_multiclass_counts_every_other_class_as_hard():

    rng = np.random.default_rng(0)

    X = np.vstack([rng.normal(0, 1, (30, 2)),
                   rng.normal(0, 1, (30, 2)),
                   rng.normal(0, 1, (6, 2))])

    y = np.array([0] * 30 + [1] * 30 + [2] * 6)

    assert can_augment(X, y, 2, "ADASYN", 10)

    X_new, y_new = augment(X, y, 2, "ADASYN", 10, np.random.default_rng(0))

    assert X_new.shape == (10, 2) and np.all(y_new == 2)


# ---------------------------------------------------------------------------
# Infeasible requests: masked, explicit errors, never a silent substitution
# ---------------------------------------------------------------------------

def test_singleton_class_only_allows_ros():

    X = np.array([[0.0, 0.0], [5.0, 5.0], [6.0, 5.0], [5.0, 6.0]])

    y = np.array([1, 0, 0, 0])

    assert can_augment(X, y, 1, "ROS", 3)

    for method in ("SMOTE", "ADASYN", "Gaussian"):

        assert not can_augment(X, y, 1, method, 3), method

        error = expect(InfeasibleAugmentationError, augment,
                       X, y, 1, method, 3, np.random.default_rng(0))

        assert method in str(error)
        assert "at least 2" in str(error)


def test_identical_rows_make_interpolation_and_noise_infeasible():

    X = np.array([[1.0, 2.0]] * 4 + [[5.0, 5.0], [6.0, 5.0], [7.0, 7.0]])

    y = np.array([1] * 4 + [0] * 3)

    assert can_augment(X, y, 1, "ROS", 5)

    for method in ("SMOTE", "ADASYN", "Gaussian"):

        assert not can_augment(X, y, 1, method, 5), method


def test_adasyn_is_infeasible_when_classes_do_not_touch():

    X, y = two_clusters()

    keep = y == 0

    keep[200:220] = True                    # keep only cluster A of class 1

    X, y = X[keep], y[keep]

    assert can_augment(X, y, 1, "SMOTE", 5)           # SMOTE still works
    assert not can_augment(X, y, 1, "ADASYN", 5)

    error = expect(InfeasibleAugmentationError, augment,
                   X, y, 1, "ADASYN", 5, np.random.default_rng(0))

    assert "other class" in str(error)


def test_class_with_no_rows_and_single_class_data():

    X, y = breast_cancer()

    for method in SUPPORTED_METHODS:

        assert not can_augment(X, y, 7, method, 3)

    X_one, y_one = X[y == 0], y[y == 0]

    assert not can_augment(X_one, y_one, 0, "ADASYN", 3)
    assert can_augment(X_one, y_one, 0, "SMOTE", 3)


def test_non_positive_count_is_not_augmentable():

    X, y = breast_cancer()

    for method in SUPPORTED_METHODS:

        assert not can_augment(X, y, 0, method, 0)
        assert "not positive" in infeasible_reason(X, y, 0, method, 0)

        expect(InfeasibleAugmentationError, augment,
               X, y, 0, method, 0, np.random.default_rng(0))


def test_infeasible_reason_is_none_when_feasible():

    X, y = breast_cancer()

    assert infeasible_reason(X, y, 0, "SMOTE", 5) is None


def test_unknown_method_is_an_error_not_false():

    X, y = breast_cancer()

    expect(UnknownMethodError, can_augment, X, y, 0, "Latent", 3)
    expect(UnknownMethodError, augment, X, y, 0, "smote", 3,
           np.random.default_rng(0))

    # UnknownMethodError is also a ValueError for callers that catch that.
    expect(ValueError, can_augment, X, y, 0, "Latent", 3)


def test_invalid_counts_and_shapes_are_rejected():

    X, y = breast_cancer()

    rng = np.random.default_rng(0)

    expect(ValueError, augment, X, y, 0, "ROS", 2.5, rng)
    expect(ValueError, augment, X, y, 0, "ROS", True, rng)
    expect(ValueError, augment, X[0], y, 0, "ROS", 3, rng)
    expect(ValueError, augment, X, y[:-1], 0, "ROS", 3, rng)

    # NumPy integers are fine.
    X_new, _ = augment(X, y, 0, "ROS", np.int64(4), rng)

    assert X_new.shape[0] == 4


def test_wrong_result_size_is_never_returned():
    """If a generator ever returns the wrong row count, augment must raise."""

    original = sampler._METHODS["ROS"]

    try:

        sampler._METHODS["ROS"] = (
            original[0],
            lambda X, y, c, n, rng: X[y == c][: n - 1]       # one row short
        )

        X, y = breast_cancer()

        error = expect(AugmentationError, augment,
                       X, y, 0, "ROS", 5, np.random.default_rng(0))

        assert "shape" in str(error)

        sampler._METHODS["ROS"] = (
            original[0],
            lambda X, y, c, n, rng: np.full((n, X.shape[1]), np.nan)
        )

        expect(AugmentationError, augment,
               X, y, 0, "ROS", 5, np.random.default_rng(0))

    finally:

        sampler._METHODS["ROS"] = original


def test_k_neighbors_validation_and_small_class_k():

    X, y = breast_cancer()

    expect(ValueError, strategies.smote_generate, X, y, 0, 5,
           np.random.default_rng(0), k_neighbors=0)

    # Huge configured k is lowered to class size - 1 instead of failing.
    X_new = strategies.smote_generate(
        X, y, 0, 5, np.random.default_rng(0), k_neighbors=10 ** 6
    )

    assert X_new.shape == (5, X.shape[1])


# ---------------------------------------------------------------------------
# ADASYN ratio cache
# ---------------------------------------------------------------------------

def test_cache_is_used_only_for_read_only_arrays():

    strategies._RATIO_CACHE.clear()

    X, y = breast_cancer(read_only=False)

    can_augment(X, y, 0, "ADASYN", 5)

    assert len(strategies._RATIO_CACHE) == 0        # writeable: not cached

    X.setflags(write=False)
    y.setflags(write=False)

    can_augment(X, y, 0, "ADASYN", 5)
    can_augment(X, y, 0, "ADASYN", 9)               # same entry, different n

    assert len(strategies._RATIO_CACHE) == 1


def test_editing_a_writeable_array_never_returns_stale_results():

    X, y = two_clusters()

    keep = np.ones(len(y), dtype=bool)

    keep[220:] = False                              # only far cluster A of class 1

    X, y = X[keep].copy(), y[keep].copy()

    assert not can_augment(X, y, 1, "ADASYN", 5)

    X[200:] = 0.0 + np.random.default_rng(1).normal(0, 0.1, X[200:].shape)

    assert can_augment(X, y, 1, "ADASYN", 5)        # class 1 now overlaps class 0


# ---------------------------------------------------------------------------
# Environment integration (toolbox wired into FeatureAugmentationEnv)
# ---------------------------------------------------------------------------

from src.environment.joint_environment import FeatureAugmentationEnv


def make_env(light_mode=True):
    """Breast Cancer env: F = 30, class 0 budget 115, class 1 budget 0."""

    X, y = load_breast_cancer(return_X_y=True)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return FeatureAugmentationEnv(
        X_train, y_train, X_val, y_val, light_mode=light_mode
    )


def test_env_offers_all_four_methods_and_reports_status():

    env = make_env()

    assert env.available_augmentation_methods == list(SUPPORTED_METHODS)

    _, info = env.reset(seed=0)

    assert info["component_status"]["augmentation"] == "full_toolbox"


def test_env_executes_every_method_and_amount_exactly():
    """Actions 0-11 = class 0 x [SMOTE, ADASYN, ROS, Gaussian] x 3 amounts."""

    env = make_env()

    noop = env.n_feature_actions - 1

    for action in range(12):

        env.reset(seed=3)

        _, _, _, _, info = env.step(
            {"feature_agent": noop, "augmentation_agent": action}
        )

        method_index, amount_index = divmod(action % 12, 3)

        assert info["augmentation_method"] == SUPPORTED_METHODS[method_index]
        assert info["target_class"] == 0
        assert info["nominal_amount"] == env.augmentation_amounts[amount_index]
        assert info["effective_amount"] == info["nominal_amount"]
        assert info["samples_added"] == info["effective_amount"]

        n = info["samples_added"]

        # Rows were appended with all original columns and the right labels.
        assert env.X_train.shape == (len(env.X_train_original) + n, 30)
        assert np.all(env.y_train[-n:] == 0)
        assert np.all(np.isfinite(env.X_train))

        # Budgets are charged with the actual number of rows.
        assert env.remaining_budget == env.total_budget - n
        assert env.remaining_class_budgets[0] == env.class_budgets[0] - n


def test_env_effective_amount_is_capped_by_the_remaining_budget():

    env = make_env()

    env.reset(seed=0)

    env.remaining_budget = 4
    env.remaining_class_budgets[0] = 4

    # Action 3 = class 0, ADASYN, nominal 6 -> effective 4.
    assert env._get_augmentation_action_mask()[3]

    _, _, _, _, info = env.step(
        {"feature_agent": env.n_feature_actions - 1, "augmentation_agent": 3}
    )

    assert info["nominal_amount"] == 6
    assert info["effective_amount"] == 4
    assert info["samples_added"] == 4
    assert env.X_train.shape[0] == len(env.X_train_original) + 4


def test_env_same_seed_same_augmented_data():

    def run():

        # Full mode: patience 5 > 4 steps, so the episode cannot end early.
        env = make_env(light_mode=False)

        env.reset(seed=11)

        for action in (0, 4, 8, 11):

            env.step({"feature_agent": env.n_feature_actions - 1,
                      "augmentation_agent": action})

        return env.X_train.copy()

    assert np.array_equal(run(), run())


def test_env_masks_infeasible_methods_and_never_substitutes_ros():
    """Class 0 has a single row: only ROS is feasible for it."""

    rng = np.random.default_rng(0)

    X = rng.normal(size=(41, 4))

    y = np.array([0] + [1] * 40)

    env = FeatureAugmentationEnv(X, y, X, y, light_mode=True)

    _, info = env.reset(seed=0)

    mask = info["action_masks"]["augmentation_agent"]

    # class 0 actions: SMOTE 0-2, ADASYN 3-5, ROS 6-8, Gaussian 9-11
    assert not mask[0:6].any()
    assert mask[6:9].all()
    assert not mask[9:12].any()
    assert not mask[12:24].any()          # class 1 has no budget
    assert mask[24]                       # No-op

    rows_before = env.X_train.copy()

    for infeasible_action in (0, 3, 9):

        expect(ValueError, env.step, {
            "feature_agent": env.n_feature_actions - 1,
            "augmentation_agent": infeasible_action,
        })

        # The environment is untouched: no rows added, no method swapped in.
        assert np.array_equal(env.X_train, rows_before)
        assert env.current_step == 0
        assert env.remaining_budget == env.total_budget

    # The feasible method still works.
    _, _, _, _, info = env.step({
        "feature_agent": env.n_feature_actions - 1,
        "augmentation_agent": 6,
    })

    assert info["augmentation_method"] == "ROS"
    assert info["samples_added"] == env.augmentation_amounts[0]


def test_env_multiclass_actions_follow_the_encoding_formula():

    rng = np.random.default_rng(2)

    X = rng.normal(size=(90, 5))

    y = np.repeat([0, 1, 2], [50, 25, 15])

    env = FeatureAugmentationEnv(X, y, X, y, light_mode=True)

    _, info = env.reset(seed=0)

    M, K = 4, 3

    mask = info["action_masks"]["augmentation_agent"]

    for class_index in (1, 2):

        for method_index in range(M):

            for amount_index in range(K):

                action = class_index * M * K + method_index * K + amount_index

                assert mask[action], action

    assert not mask[0:M * K].any()                   # class 0 is the majority

    _, _, _, _, info = env.step({
        "feature_agent": env.n_feature_actions - 1,
        "augmentation_agent": 2 * M * K + 1 * K + 0,  # class 2, ADASYN, 5%
    })

    assert info["target_class"] == 2
    assert info["augmentation_method"] == "ADASYN"
    assert np.all(env.y_train[-info["samples_added"]:] == 2)


def test_env_random_masked_policy_episodes_stay_valid():
    """Stand-in for DQN/PPO: random valid actions must never break the env."""

    env = make_env()

    rng = np.random.default_rng(0)

    used = set()

    for episode in range(3):

        states, info = env.reset(seed=episode)

        done = False

        while not done:

            masks = info["action_masks"]

            actions = {
                agent: int(rng.choice(np.flatnonzero(masks[agent])))
                for agent in ("feature_agent", "augmentation_agent")
            }

            states, reward, terminated, truncated, info = env.step(actions)

            assert env.observation_space.contains(states)
            assert np.isfinite(reward)
            assert info["samples_added"] == info["effective_amount"]

            if info["augmentation_method"] is not None:

                used.add(info["augmentation_method"])

            done = terminated or truncated

        assert info["remaining_budget"] >= 0
        assert np.all(info["class_remaining_budgets"] >= 0)

    assert len(used) >= 3                 # the policy really exercised methods


def test_env_originals_stay_protected_after_augmentation():

    env = make_env(light_mode=False)       # patience 5 > the 4 steps below

    env.reset(seed=0)

    before = env.X_train_original.copy()

    for action in (0, 4, 8, 10):

        env.step({"feature_agent": env.n_feature_actions - 1,
                  "augmentation_agent": action})

    assert np.array_equal(env.X_train_original, before)
    assert not env.X_train_original.flags.writeable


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

    print(f"\nAll {len(tests)} augmentation tests passed!")
