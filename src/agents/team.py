"""The two agents acting together (the shared loop of spec section 8).

``AgentTeam`` bundles a feature agent and an augmentation agent and gives the
shared training loop three guarantees:

* both actions are chosen from the SAME snapshot (one call, one pair of
  states and masks);
* both agents receive the same SHARED reward for a transition, once each;
* ``end_episode`` reaches both agents.

Typical loop::

    team = AgentTeam.from_env(env, feature_learner, augmentation_learner)
    states, info = env.reset(seed=seed)
    done = False
    while not done:
        masks = info["action_masks"]
        actions = team.select_actions(states, masks)
        next_states, reward, terminated, truncated, next_info = env.step(actions)
        team.observe(states, masks, actions, reward, next_states,
                     next_info["action_masks"], terminated, truncated)
        states, info = next_states, next_info
        done = terminated or truncated
    team.end_episode()
"""

import os

from src.agents.augmentation_agent import AugmentationAgent
from src.agents.feature_agent import FeatureSelectionAgent


AGENT_KEYS = ("feature_agent", "augmentation_agent")


def _check_keys(mapping, name):

    if set(mapping) != set(AGENT_KEYS):

        raise ValueError(
            f"{name} must have exactly the keys {list(AGENT_KEYS)}, "
            f"got {sorted(mapping)}"
        )


class AgentTeam:

    def __init__(self, feature_agent, augmentation_agent):

        self.feature_agent = feature_agent

        self.augmentation_agent = augmentation_agent

    @classmethod
    def from_env(cls, env, feature_learner=None, augmentation_learner=None,
                 feature_names=None):
        """Create both agents sized for ``env`` (sizes are cross-checked)."""

        return cls(
            FeatureSelectionAgent.from_env(
                env, feature_learner, feature_names
            ),
            AugmentationAgent.from_env(env, augmentation_learner),
        )

    @property
    def agents(self):

        return {
            "feature_agent": self.feature_agent,
            "augmentation_agent": self.augmentation_agent,
        }

    def select_actions(self, states, masks, *, explore=True):
        """Joint action ``{"feature_agent": int, "augmentation_agent": int}``."""

        _check_keys(states, "states")

        _check_keys(masks, "masks")

        return {
            key: agent.select_action(states[key], masks[key], explore=explore)
            for key, agent in self.agents.items()
        }

    def observe(self, states, masks, actions, reward, next_states,
                next_masks, terminated, truncated):
        """Give each agent its own transition and the shared ``reward``."""

        for name, value in (("states", states), ("masks", masks),
                            ("actions", actions), ("next_states", next_states),
                            ("next_masks", next_masks)):

            _check_keys(value, name)

        for key, agent in self.agents.items():

            agent.observe(
                states[key], masks[key], actions[key], reward,
                next_states[key], next_masks[key], terminated, truncated
            )

    def end_episode(self):

        for agent in self.agents.values():

            agent.end_episode()

    def save(self, directory):
        """Save both learners as ``<directory>/feature_agent`` and
        ``<directory>/augmentation_agent`` (a learner may add an extension)."""

        os.makedirs(directory, exist_ok=True)

        for key, agent in self.agents.items():

            agent.save(os.path.join(directory, key))

    def describe_actions(self, actions, *, feature_mask_before=None,
                         effective_amount=None):
        """Readable description of a joint action (for decision logs).

        ``feature_mask_before`` is the feature mask before the step;
        ``effective_amount`` is ``info["effective_amount"]`` after it.
        """

        _check_keys(actions, "actions")

        return {
            "feature_agent": self.feature_agent.describe_action(
                actions["feature_agent"], feature_mask_before
            ),
            "augmentation_agent": self.augmentation_agent.describe_action(
                actions["augmentation_agent"], effective_amount
            ),
        }
