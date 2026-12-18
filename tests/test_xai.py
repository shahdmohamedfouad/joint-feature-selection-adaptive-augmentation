"""Tests for the XAI module (Member 6). Run: python -m pytest -q tests/test_xai.py"""

import json

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.agents import AgentTeam
from src.agents.policies import RandomMaskedLearner
from src.environment.joint_environment import FeatureAugmentationEnv
from src.xai import (
    DecisionLogger,
    SHAPCache,
    compare_shap,
    explain_augmentation_decision,
    explain_feature_decision,
    explain_misclassified,
    shap_fn,
    weak_region_fn,
)


@pytest.fixture(scope="module")
def data():
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


@pytest.fixture(scope="module")
def fitted(data):
    X_train, X_val, y_train, y_val = data
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X_train[:, :10], y_train)
    return model, X_train, X_val, y_train, y_val


def make_env(data, **kw):
    X_train, X_val, y_train, y_val = data
    return FeatureAugmentationEnv(X_train, y_train, X_val, y_val, light_mode=True, **kw)


# ---------------- SHAP ----------------

def test_shap_shape_order_and_dropped_features_are_zero(fitted):
    model, X_train, *_ = fitted
    mask = np.zeros(30, dtype=bool)
    mask[:10] = True
    out = shap_fn(model, X_train[:50, :10], mask, np.array([0, 1]))
    assert out.shape == (30, 2)
    assert np.all(np.isfinite(out)) and np.all(out >= 0)
    assert not out[10:].any()
    assert out[:10].sum() > 0


def test_shap_rejects_wrong_number_of_columns(fitted):
    model, X_train, *_ = fitted
    mask = np.ones(30, dtype=bool)
    with pytest.raises(ValueError):
        shap_fn(model, X_train[:5, :10], mask, np.array([0, 1]))


def test_shap_mean_abs_matches_direct_computation(fitted):
    import shap
    model, X_train, *_ = fitted
    mask = np.zeros(30, dtype=bool)
    mask[:10] = True
    out = shap_fn(model, X_train[:20, :10], mask, np.array([0, 1]))
    raw = np.asarray(shap.TreeExplainer(model).shap_values(X_train[:20, :10]))
    if raw.ndim == 3 and raw.shape[0] == 2:      # old list-style output
        raw = np.moveaxis(raw, 0, -1)
    assert np.allclose(out[:10], np.abs(raw).mean(axis=0))


# ---------------- Weak regions ----------------

def test_weak_region_range_and_values():
    classes = np.array([0, 1])
    y = np.array([0, 0, 1, 1])
    perfect = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    assert np.allclose(weak_region_fn(y, perfect, classes), [0, 0])
    wrong = perfect[:, ::-1]
    assert np.allclose(weak_region_fn(y, wrong, classes), [1, 1])
    mixed = np.array([[0.6, 0.4], [0.2, 0.8], [0, 1], [0, 1]])
    # class 0: misclass 0.5, soft error (0.4 + 0.8)/2 = 0.6 -> 0.55
    assert np.allclose(weak_region_fn(y, mixed, classes), [0.55, 0.0])


def test_weak_region_missing_class_and_bad_shape():
    classes = np.array([0, 1, 2])
    y = np.array([0, 1])
    p = np.array([[0.5, 0.5, 0], [0, 1, 0]])
    s = weak_region_fn(y, p, classes)
    assert s.shape == (3,) and s[2] == 0 and np.all((s >= 0) & (s <= 1))
    with pytest.raises(ValueError):
        weak_region_fn(y, p[:, :2], classes)


# ---------------- Cache ----------------

def test_cache_refresh_rules():
    cache = SHAPCache(refresh_interval=3)
    calls = []
    compute = lambda: calls.append(1) or np.ones((2, 2))
    m = np.array([True, True])
    cache.get(0, m, compute)          # first call -> compute
    cache.get(1, m, compute)          # hit
    cache.get(2, m, compute)          # hit
    cache.get(3, m, compute)          # interval reached -> compute
    cache.get(4, np.array([True, False]), compute)   # mask changed -> compute
    assert len(calls) == 3 and cache.n_hits == 2
    cache.clear()
    cache.get(5, m, compute)
    assert len(calls) == 4


# ---------------- Environment integration ----------------

def test_env_states_contain_real_xai(data):
    env = make_env(data)
    states, info = env.reset(seed=42)
    assert info["component_status"]["xai"] == "shap_weak_region"
    F, C = env.n_features, env.n_classes
    shap_block = states["feature_agent"][F:F + F * C]
    assert shap_block.max() == pytest.approx(1.0)   # normalised by global max
    assert env.observation_space["feature_agent"].contains(states["feature_agent"])
    assert env.observation_space["augmentation_agent"].contains(states["augmentation_agent"])
    weak = states["augmentation_agent"][3 * C:4 * C]
    assert np.allclose(weak, weak_region_fn(env.y_val, env.y_prob, env.classes), atol=1e-6)


def test_env_dropped_feature_has_zero_shap_and_cache_resets(data):
    env = make_env(data)
    env.reset(seed=1)
    noop_aug = env.action_space["augmentation_agent"].n - 1
    states, *_ = env.step({"feature_agent": 0, "augmentation_agent": noop_aug})
    F, C = env.n_features, env.n_classes
    shap_block = states["feature_agent"][F:F + F * C].reshape(F, C)
    assert not env.feature_mask[0] and not shap_block[0].any()
    assert env.xai_provider.cache.n_computations == 2   # reset + mask change
    env.reset(seed=1)
    assert env.xai_provider.cache.n_computations == 1   # cleared on reset


def test_env_without_xai_gives_zero_blocks(data):
    env = make_env(data, use_xai=False)
    states, info = env.reset(seed=0)
    F, C = env.n_features, env.n_classes
    assert not states["feature_agent"][F:F + F * C].any()
    assert info["component_status"]["xai"] == "disabled"


# ---------------- LIME ----------------

def test_lime_explains_misclassified_rows(data):
    env = make_env(data)
    env.reset(seed=42)
    out = explain_misclassified(env, max_rows=2, num_samples=300)
    assert len(out) >= 1
    first = out[0]
    assert first["true_class"] != first["predicted_class"]
    assert len(first["weights"]) > 0
    json.dumps(out)


# ---------------- Explanations and logger ----------------

def test_decision_explanations_text():
    shap_m = np.array([[0.5, 0.5], [0.01, 0.01], [0.3, 0.3]])
    mask = np.array([True, True, True])
    e = explain_feature_decision(1, mask, shap_m, feature_names=["a", "b", "c"])
    assert e["decision"] == "drop" and e["shap_rank_among_kept"] == 3 and "'b'" in e["text"]
    assert explain_feature_decision(3, mask, shap_m)["decision"] == "no_op"
    a = explain_augmentation_decision(
        {"target_class": 0, "augmentation_method": "SMOTE", "effective_amount": 10},
        np.array([0.6, 0.1]), classes=np.array([0, 1]))
    assert a["decision"] == "augment" and "weakest" in a["text"]
    assert explain_augmentation_decision({"target_class": None}, np.zeros(2))["decision"] == "no_op"


def test_decision_logger_writes_jsonl(data, tmp_path):
    env = make_env(data)
    states, info = env.reset(seed=3)
    team = AgentTeam.from_env(env, RandomMaskedLearner(seed=0), RandomMaskedLearner(seed=1))
    logger = DecisionLogger(log_dir=str(tmp_path), run_id="t", dataset="bc", algorithm="random", seed=3)
    for _ in range(3):
        shap_b, weak_b, mask_b = env.last_shap_scores, env.last_weak_region_scores, env.feature_mask.copy()
        actions = team.select_actions(states, info["action_masks"])
        states, r, term, trunc, info = env.step(actions)
        logger.log_step(0, env, actions, info, shap_before=shap_b, weak_before=weak_b, mask_before=mask_b)
        if term or trunc:
            break
    lines = open(logger.path).read().strip().splitlines()
    assert len(lines) >= 1
    rec = json.loads(lines[0])
    assert "explanation" in rec and "text" in rec["explanation"]["feature_agent"]


def test_compare_shap():
    before = np.array([[1.0, 1.0], [0.5, 0.5], [0.1, 0.1]])
    after = np.array([[0.2, 0.2], [0.5, 0.5], [0.9, 0.9]])
    c = compare_shap(before, after, ["a", "b", "c"], top_k=2)
    assert c["top_before"][0] == "a" and c["top_after"][0] == "c"
    assert c["spearman_rank_correlation"] < 0
    assert compare_shap(before, before)["spearman_rank_correlation"] == pytest.approx(1.0)
