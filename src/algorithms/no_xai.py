"""No-XAI-State ablation helpers and learner wrapper (Phase 3).

Removes the XAI state blocks (``shap`` for ``feature_agent`` and
``weak_region`` for ``augmentation_agent``) using ``src.environment.state.remove_blocks``
so DQN and QMIX networks train on the compact non-XAI observation spaces
(``2F + C`` and ``3C + 1``; global state ``2F + 4C + 1``) while staying 100%
compatible with ``AgentTeam`` and ``FeatureAugmentationEnv(..., use_xai=False)``.
"""

import json
import os

import numpy as np

from src.environment.state import (
    XAI_BLOCKS,
    augmentation_state_layout,
    feature_state_layout,
    layout_size,
    remove_blocks,
)


def no_xai_state_dims(n_features, n_classes):
    """Return ``(feature_dim_no_xai, aug_dim_no_xai)`` after removing XAI blocks."""

    f_layout = feature_state_layout(n_features, n_classes)
    a_layout = augmentation_state_layout(n_classes)
    f_removed = sum(
        f_layout[b].stop - f_layout[b].start for b in XAI_BLOCKS["feature_agent"]
    )
    a_removed = sum(
        a_layout[b].stop - a_layout[b].start for b in XAI_BLOCKS["augmentation_agent"]
    )
    return layout_size(f_layout) - f_removed, layout_size(a_layout) - a_removed


def strip_xai_from_state(state, agent_key, n_features, n_classes):
    """Remove XAI blocks from one state (or batch of states) for ``agent_key``."""

    if agent_key == "feature_agent":
        layout = feature_state_layout(n_features, n_classes)
    elif agent_key == "augmentation_agent":
        layout = augmentation_state_layout(n_classes)
    else:
        raise ValueError(f"Unknown agent_key {agent_key!r}")

    stripped = remove_blocks(state, layout, XAI_BLOCKS[agent_key])
    return np.asarray(stripped, dtype=np.float32)


class NoXAILearnerAdapter:
    """Wraps a single-agent learner so XAI blocks are stripped before it runs.

    ``AgentTeam`` validates full-dimension environment states (e.g. from
    ``FeatureAugmentationEnv(..., use_xai=False)``), while this adapter strips
    ``XAI_BLOCKS[agent_key]`` so the underlying ``DQNLearner`` or QMIX adapter
    operates purely on ``state_without_xai`` dimensions.
    """

    def __init__(self, inner_learner, agent_key, n_features, n_classes):

        self.inner = inner_learner
        self.agent_key = agent_key
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)

        if agent_key == "feature_agent":
            self._layout = feature_state_layout(self.n_features, self.n_classes)
        elif agent_key == "augmentation_agent":
            self._layout = augmentation_state_layout(self.n_classes)
        else:
            raise ValueError(f"Unknown agent_key {agent_key!r}")

        self._blocks = XAI_BLOCKS[self.agent_key]

    def _strip(self, state):

        return np.asarray(
            remove_blocks(state, self._layout, self._blocks), dtype=np.float32
        )

    def select_action(self, state, action_mask, *, explore=True):

        return self.inner.select_action(
            self._strip(state), action_mask, explore=explore
        )

    def observe(
        self,
        state,
        action_mask,
        action,
        reward,
        next_state,
        next_action_mask,
        terminated,
        truncated,
    ):

        self.inner.observe(
            self._strip(state),
            action_mask,
            action,
            reward,
            self._strip(next_state),
            next_action_mask,
            terminated,
            truncated,
        )

    def end_episode(self):

        self.inner.end_episode()

    def save(self, path):

        self.inner.save(path)
        meta_path = os.fspath(path) + ".json"
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as handle:
                meta = json.load(handle)
            meta["no_xai_stripped"] = True
            meta["n_features"] = self.n_features
            meta["n_classes"] = self.n_classes
            with open(meta_path, "w", encoding="utf-8") as handle:
                json.dump(meta, handle, indent=2)

    def current_epsilon(self):

        return self.inner.current_epsilon()

    @property
    def update_log(self):

        return self.inner.update_log

    @property
    def update_count(self):

        return self.inner.update_count

    @property
    def episode_count(self):

        return self.inner.episode_count

    @property
    def total_steps(self):

        return self.inner.total_steps
