"""Unit tests for src/environment/state.py.

Run with either:
    python -m tests.test_state
    python -m pytest tests/test_state.py
"""

import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.environment.joint_environment import FeatureAugmentationEnv
from src.environment import state as S


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_env(light_mode=True):
    """Breast Cancer environment: F = 30, C = 2, class budget [115, 0]."""

    X, y = load_breast_cancer(return_X_y=True)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    env = FeatureAugmentationEnv(
        X_train, y_train, X_val, y_val, light_mode=light_mode
    )

    return env


# ---------------------------------------------------------------------------
# Whole-state contract
# ---------------------------------------------------------------------------

def test_dimension_helpers():

    assert S.feature_state_dim(30, 2) == 122
    assert S.augmentation_state_dim(2) == 9
    assert S.feature_state_dim(8, 3) == 2 * 8 + 8 * 3 + 3
    assert S.augmentation_state_dim(3) == 13


def test_states_match_observation_space():

    env = make_env()

    states, _ = env.reset(seed=42)

    assert set(states) == {"feature_agent", "augmentation_agent"}

    assert states["feature_agent"].shape == (122,)
    assert states["augmentation_agent"].shape == (9,)

    for vector in states.values():

        assert vector.dtype == np.float32
        assert np.all(np.isfinite(vector))
        assert np.all((vector >= 0) & (vector <= 1))

    assert env.observation_space.contains(states)


def test_blocks_are_in_the_documented_order():
    """Slice the feature state by block and compare with the env values."""

    env = make_env()

    env.reset(seed=42)

    F, C = env.n_features, env.n_classes

    shap = np.random.default_rng(0).random((F, C))

    state = S.build_states(env, shap_scores=shap)["feature_agent"]

    mask_block = state[:F]
    shap_block = state[F:F + F * C]
    corr_block = state[F + F * C:2 * F + F * C]
    f1_block = state[2 * F + F * C:]

    assert np.array_equal(mask_block, np.ones(F))
    assert np.allclose(shap_block, (shap / shap.max()).reshape(-1), atol=1e-6)
    assert np.allclose(corr_block, S.mean_abs_correlation(env.X_train_original),
                       atol=1e-6)
    assert np.allclose(f1_block, env.per_class_f1, atol=1e-6)


# ---------------------------------------------------------------------------
# Feature agent blocks
# ---------------------------------------------------------------------------

def test_mask_block_follows_feature_mask():

    env = make_env()

    env.reset(seed=42)

    env.step({"feature_agent": 3, "augmentation_agent": env.n_augmentation_actions - 1})

    state = S.build_states(env)["feature_agent"]

    expected = np.ones(env.n_features)

    expected[3] = 0

    assert np.array_equal(state[:env.n_features], expected)


def test_mean_abs_correlation_hand_computed():

    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    # columns: a, b = 2a + 1 (correlation 1 with a), c = -a (|corr| 1),
    # d = constant (undefined correlation -> 0).
    X = np.column_stack([a, 2 * a + 1, -a, np.ones(5)])

    result = S.mean_abs_correlation(X)

    # Feature a: (1 + 1 + 0) / 3 ; the constant column contributes 0.
    assert np.allclose(result[:3], 2 / 3)
    assert result[3] == 0.0
    assert np.all(np.isfinite(result))


def test_mean_abs_correlation_degenerate_inputs():

    assert np.array_equal(S.mean_abs_correlation(np.ones((1, 3))), np.zeros(3))
    assert np.array_equal(S.mean_abs_correlation(np.ones((5, 1))), np.zeros(1))


def test_shap_none_is_zero():

    block = S.normalise_shap(None, np.ones(4, dtype=bool), 4, 2)

    assert block.shape == (4, 2)
    assert not block.any()


def test_shap_global_max_normalisation_and_feature_major_flatten():

    mask = np.ones(3, dtype=bool)

    raw = np.array([[1.0, 2.0],
                    [4.0, 0.5],
                    [0.0, 1.0]])

    block = S.normalise_shap(raw, mask, 3, 2)

    assert block.max() == 1.0
    assert np.allclose(block, raw / 4.0)

    # Feature-major: row f occupies positions f*C ... f*C + C - 1.
    flat = block.reshape(-1)

    assert flat[1 * 2 + 0] == 1.0       # feature 1, class 0
    assert flat[0 * 2 + 1] == 0.5       # feature 0, class 1


def test_shap_excluded_features_are_zero_and_do_not_set_the_maximum():

    mask = np.array([True, False, True])

    raw = np.array([[1.0, 2.0],
                    [10.0, 10.0],       # excluded: must be ignored entirely
                    [0.5, 0.0]])

    block = S.normalise_shap(raw, mask, 3, 2)

    assert not block[1].any()
    assert block.max() == 1.0           # max is 2.0 among kept features
    assert np.allclose(block[0], [0.5, 1.0])


def test_shap_all_zero_and_bad_values():

    mask = np.ones(2, dtype=bool)

    assert not S.normalise_shap(np.zeros((2, 2)), mask, 2, 2).any()

    dirty = np.array([[np.nan, np.inf], [1.0, -2.0]])

    block = S.normalise_shap(dirty, mask, 2, 2)

    assert np.all(np.isfinite(block))
    assert np.all((block >= 0) & (block <= 1))


def test_shap_wrong_shape_raises():

    try:
        S.normalise_shap(np.zeros((3, 2)), np.ones(4, dtype=bool), 4, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong SHAP shape was accepted")


def test_correlation_is_cached_on_the_environment():

    env = make_env()

    env.reset(seed=42)

    first = env._state_corr_cache

    env.step({"feature_agent": 1, "augmentation_agent": env.n_augmentation_actions - 1})

    assert env._state_corr_cache is first      # not recomputed


# ---------------------------------------------------------------------------
# Augmentation agent blocks
# ---------------------------------------------------------------------------

def test_class_count_fractions():

    y = np.array([0, 0, 0, 1])

    assert np.allclose(S.class_count_fractions(y, [0, 1]), [0.75, 0.25])
    assert np.allclose(S.class_count_fractions(np.array([]), [0, 1]), [0, 0])


def test_class_error_rates_hand_computed():

    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0])

    # class 0 recall 1/2 -> error 0.5 ; class 1 recall 2/3 -> error 1/3
    assert np.allclose(
        S.class_error_rates(y_true, y_pred, [0, 1]), [0.5, 1 / 3]
    )

    # A class with no validation rows gets 0, not NaN.
    assert S.class_error_rates(y_true, y_pred, [0, 1, 2])[2] == 0.0


def test_class_uncertainty_hand_computed():

    y_true = np.array([0, 0, 1])

    probs = np.array([[0.9, 0.1],       # 1 - 0.9 = 0.1
                      [0.6, 0.4],       # 1 - 0.6 = 0.4
                      [0.3, 0.7]])      # 1 - 0.7 = 0.3

    assert np.allclose(
        S.class_uncertainty(y_true, probs, [0, 1]), [0.25, 0.3]
    )


def test_augmentation_state_at_reset_and_after_a_step():

    env = make_env()

    states, _ = env.reset(seed=42)

    aug = states["augmentation_agent"]

    C = env.n_classes

    # class fractions: 170 / 455 and 285 / 455
    assert np.allclose(aug[:C], [170 / 455, 285 / 455], atol=1e-6)

    assert aug[-1] == 1.0                       # full budget

    # XAI integrated (Member 6): weak-region block holds the real scores.
    from src.xai.shap_explainer import weak_region_fn
    assert np.allclose(aug[3 * C:4 * C],
                       weak_region_fn(env.y_val, env.y_prob, env.classes), atol=1e-6)

    # ROS (action 7 = class 0, ROS, 12 rows). Budget 115 -> 103.
    states, *_ = env.step({"feature_agent": env.n_features,
                           "augmentation_agent": 7})

    aug = states["augmentation_agent"]

    assert np.allclose(aug[:C], [182 / 467, 285 / 467], atol=1e-6)

    assert np.isclose(aug[-1], 103 / 115, atol=1e-6)


def test_budget_ratio_is_zero_when_initial_budget_is_zero():

    env = make_env()

    X, y = env.X_train_original, env.y_train_original

    keep = np.concatenate([np.where(y == 0)[0][:100],
                           np.where(y == 1)[0][:100]])

    balanced = FeatureAugmentationEnv(
        X[keep], y[keep], env.X_val, env.y_val, light_mode=True
    )

    states, _ = balanced.reset(seed=42)

    assert balanced.initial_budget == 0
    assert states["augmentation_agent"][-1] == 0.0


def test_weak_region_scores_passed_through_and_clipped():

    env = make_env()

    env.reset(seed=42)

    C = env.n_classes

    aug = S.build_states(env, weak_region_scores=[0.25, 3.0])["augmentation_agent"]

    assert np.allclose(aug[3 * C:4 * C], [0.25, 1.0])


def test_weak_region_wrong_shape_raises():

    env = make_env()

    env.reset(seed=42)

    try:
        S.build_states(env, weak_region_scores=[0.1, 0.2, 0.3])
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong weak-region shape was accepted")


def test_multiclass_dimensions():
    """C = 3 exercises every C-dependent size."""

    rng = np.random.default_rng(1)

    X = rng.normal(size=(90, 5))

    y = np.repeat([0, 1, 2], [50, 25, 15])

    env = FeatureAugmentationEnv(X, y, X, y, light_mode=True)

    states, _ = env.reset(seed=0)

    assert states["feature_agent"].shape == (S.feature_state_dim(5, 3),)
    assert states["augmentation_agent"].shape == (S.augmentation_state_dim(3),)
    assert env.observation_space.contains(states)


# ---------------------------------------------------------------------------
# Layouts (name and position of every block)
# ---------------------------------------------------------------------------

def test_layout_sizes_match_the_dimension_helpers():

    for F, C in ((30, 2), (8, 3), (2, 2), (100, 5)):

        feature = S.feature_state_layout(F, C)
        augmentation = S.augmentation_state_layout(C)

        assert S.layout_size(feature) == S.feature_state_dim(F, C)
        assert S.layout_size(augmentation) == S.augmentation_state_dim(C)

        assert tuple(feature) == S.FEATURE_STATE_BLOCKS
        assert tuple(augmentation) == S.AUGMENTATION_STATE_BLOCKS

        # Blocks are contiguous: each one starts where the previous ended.
        for layout in (feature, augmentation):

            end = 0

            for block in layout.values():

                assert block.start == end

                end = block.stop


def test_feature_layout_slices_recover_the_blocks():

    env = make_env()

    env.reset(seed=42)

    F, C = env.n_features, env.n_classes

    shap = np.random.default_rng(3).random((F, C))

    state = S.build_states(env, shap_scores=shap)["feature_agent"]

    layout = S.feature_state_layout(F, C)

    assert np.array_equal(state[layout["mask"]], env.feature_mask)

    assert np.allclose(
        state[layout["shap"]].reshape(F, C), shap / shap.max(), atol=1e-6
    )

    assert np.allclose(
        state[layout["correlation"]],
        S.mean_abs_correlation(env.X_train_original), atol=1e-6
    )

    assert np.allclose(state[layout["class_f1"]], env.per_class_f1, atol=1e-6)


def test_augmentation_layout_slices_recover_the_blocks():

    env = make_env()

    env.reset(seed=42)

    env.step({"feature_agent": env.n_features, "augmentation_agent": 7})

    C = env.n_classes

    state = S.build_states(
        env, weak_region_scores=[0.3, 0.6]
    )["augmentation_agent"]

    layout = S.augmentation_state_layout(C)

    assert np.allclose(
        state[layout["class_counts"]],
        S.class_count_fractions(env.y_train, env.classes), atol=1e-6
    )

    assert np.allclose(
        state[layout["class_errors"]],
        S.class_error_rates(env.y_val, env.y_pred, env.classes), atol=1e-6
    )

    assert np.allclose(
        state[layout["uncertainty"]],
        S.class_uncertainty(env.y_val, env.y_prob, env.classes), atol=1e-6
    )

    assert np.allclose(state[layout["weak_region"]], [0.3, 0.6], atol=1e-6)

    assert np.isclose(
        state[layout["budget_ratio"]][0],
        env.remaining_budget / env.initial_budget, atol=1e-6
    )


def test_remove_and_zero_blocks():

    layout = S.feature_state_layout(4, 2)         # 4 + 8 + 4 + 2 = 18

    state = np.arange(18, dtype=np.float32) / 18

    removed = S.remove_blocks(state, layout, ["shap"])

    assert removed.shape == (10,)
    assert np.array_equal(
        removed, np.concatenate([state[:4], state[12:]])
    )

    zeroed = S.zero_blocks(state, layout, ["shap"])

    assert zeroed.shape == (18,)
    assert not zeroed[layout["shap"]].any()
    assert np.array_equal(zeroed[:4], state[:4])
    assert state[layout["shap"]].any()                # input untouched

    # Batches (replay buffers) work too.
    batch = np.tile(state, (5, 1))

    assert S.remove_blocks(batch, layout, ["shap", "mask"]).shape == (5, 6)
    assert S.zero_blocks(batch, layout, ["mask"]).shape == (5, 18)

    # Removing nothing changes nothing.
    assert np.array_equal(S.remove_blocks(state, layout, []), state)

    try:
        S.remove_blocks(state, layout, ["no_such_block"])
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown block was accepted")


def test_xai_blocks_are_the_shap_and_weak_region_blocks():

    assert S.XAI_BLOCKS == {
        "feature_agent": ("shap",),
        "augmentation_agent": ("weak_region",),
    }

    F, C = 30, 2

    feature = S.feature_state_layout(F, C)
    augmentation = S.augmentation_state_layout(C)

    assert feature["shap"].stop - feature["shap"].start == F * C
    assert augmentation["weak_region"].stop - augmentation["weak_region"].start == C

    for name in S.XAI_BLOCKS["feature_agent"]:

        assert name in feature

    for name in S.XAI_BLOCKS["augmentation_agent"]:

        assert name in augmentation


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

    print(f"\nAll {len(tests)} state tests passed!")
