
"""Action-space counterfactual explanations for the two agents."""

from src.agents.feature_agent import FeatureSelectionAgent
from src.agents.augmentation_agent import AugmentationAgent


def _feature_distance(space, original, candidate):
    """Each feature action changes one mask bit; No-op is one alternative."""
    return 1


def _augmentation_distance(space, original, candidate):
    """Count semantic changes between augmentation action dimensions."""
    old = space.decode(original)
    new = space.decode(candidate)

    if old is None or new is None:
        return 1

    return (
        int(old.class_index != new.class_index)
        + int(old.method_index != new.method_index)
        + abs(old.amount_index - new.amount_index)
    )


def explain_action_counterfactual(agent, original_action, action_mask):
    """Find the closest valid alternative to an agent's selected action.

    This explains an action-space alternative, not a learned-policy flip.
    The function does not modify the environment or agent.
    """
    if not isinstance(agent, (FeatureSelectionAgent, AugmentationAgent)):
        raise TypeError("agent must be a FeatureSelectionAgent or AugmentationAgent")

    space = agent.action_space
    original = int(original_action)

    if original < 0 or original >= space.n_actions:
        raise ValueError("original_action is outside the action space")

    mask = agent.check_mask(action_mask)
    if not mask[original]:
        raise ValueError("original_action is not valid under action_mask")

    candidates = [
        int(action)
        for action in agent.valid_actions(mask)
        if int(action) != original
    ]

    describe = agent.describe_action

    original_description = describe(original)

    if not candidates:
        return {
            "found": False,
            "original_action": original,
            "counterfactual_action": None,
            "original_description": original_description,
            "counterfactual_description": None,
            "distance": None,
            "changed_dimensions": [],
            "explanation": "No valid alternative action exists under the current action mask.",
        }

    if isinstance(agent, FeatureSelectionAgent):
        distance_fn = _feature_distance
    else:
        distance_fn = _augmentation_distance

    ranked = sorted(
        candidates,
        key=lambda action: (distance_fn(space, original, action), action),
    )
    alternative = ranked[0]
    alternative_description = describe(alternative)

    if isinstance(agent, FeatureSelectionAgent):
        changed = ["feature_action"]
    else:
        old = space.decode(original)
        new = space.decode(alternative)

        if old is None or new is None:
            changed = ["augmentation_enabled"]
        else:
            changed = []
            if old.class_index != new.class_index:
                changed.append("target_class")
            if old.method_index != new.method_index:
                changed.append("augmentation_method")
            if old.amount_index != new.amount_index:
                changed.append("augmentation_amount")

    distance = distance_fn(space, original, alternative)

    return {
        "found": True,
        "original_action": original,
        "counterfactual_action": alternative,
        "original_description": original_description,
        "counterfactual_description": alternative_description,
        "distance": distance,
        "changed_dimensions": changed,
        "valid_candidate_count": len(candidates),
        "explanation": (
            "Closest valid alternative in the current action space. "
            "This does not claim that the learned policy would select it."
        ),
    }


def explain_feature_counterfactual(agent, original_action, action_mask):
    """Counterfactual helper for the Feature Selection Agent."""
    if not isinstance(agent, FeatureSelectionAgent):
        raise TypeError("agent must be a FeatureSelectionAgent")
    return explain_action_counterfactual(agent, original_action, action_mask)


def explain_augmentation_counterfactual(agent, original_action, action_mask):
    """Counterfactual helper for the Data Augmentation Agent."""
    if not isinstance(agent, AugmentationAgent):
        raise TypeError("agent must be an AugmentationAgent")
    return explain_action_counterfactual(agent, original_action, action_mask)
