
import numpy as np
import pytest

from src.agents.feature_agent import FeatureSelectionAgent
from src.agents.augmentation_agent import AugmentationAgent
from src.agents.policies import RandomMaskedLearner
from src.xai.counterfactual import (
    explain_action_counterfactual,
    explain_feature_counterfactual,
    explain_augmentation_counterfactual,
)


def make_feature_agent():
    return FeatureSelectionAgent(
        learner=RandomMaskedLearner(),
        n_features=4,
        n_classes=2,
    )


def make_augmentation_agent():
    return AugmentationAgent(
        learner=RandomMaskedLearner(),
        n_classes=2,
    )


def test_feature_counterfactual_returns_valid_alternative():
    agent = make_feature_agent()
    mask = np.ones(agent.action_space.n_actions, dtype=bool)
    original = 0

    result = explain_feature_counterfactual(agent, original, mask)

    assert result["found"]
    assert result["counterfactual_action"] != original
    assert mask[result["counterfactual_action"]]
    assert result["distance"] == 1


def test_augmentation_counterfactual_returns_valid_alternative():
    agent = make_augmentation_agent()
    mask = np.ones(agent.action_space.n_actions, dtype=bool)
    original = agent.action_space.encode(0, 0, 0)

    result = explain_augmentation_counterfactual(agent, original, mask)

    assert result["found"]
    assert result["counterfactual_action"] != original
    assert mask[result["counterfactual_action"]]
    assert result["distance"] >= 1


def test_no_valid_alternative():
    agent = make_feature_agent()
    mask = np.zeros(agent.action_space.n_actions, dtype=bool)
    original = 0
    mask[original] = True

    result = explain_action_counterfactual(agent, original, mask)

    assert not result["found"]
    assert result["counterfactual_action"] is None


def test_rejects_invalid_original_action():
    agent = make_feature_agent()
    mask = np.ones(agent.action_space.n_actions, dtype=bool)

    with pytest.raises(ValueError):
        explain_action_counterfactual(agent, 100, mask)


def test_rejects_original_action_masked_out():
    agent = make_feature_agent()
    mask = np.ones(agent.action_space.n_actions, dtype=bool)
    mask[0] = False

    with pytest.raises(ValueError):
        explain_action_counterfactual(agent, 0, mask)


def test_does_not_modify_action_mask():
    agent = make_feature_agent()
    mask = np.ones(agent.action_space.n_actions, dtype=bool)
    before = mask.copy()

    explain_feature_counterfactual(agent, 0, mask)

    assert np.array_equal(mask, before)
