"""Shared behaviour of the two agents.

An *agent* here is the decision-maker's definition and its safety net:

* it knows its role, its state layout and its action space;
* it validates every state, mask and action that passes through it;
* it delegates the actual learning to a *learner*.

A learner is any object with the four methods of spec section 8, which the
DQN and PPO adapters (Members 2 and 3) implement::

    select_action(state, action_mask, *, explore=True) -> int
    observe(state, action_mask, action, reward, next_state,
            next_action_mask, terminated, truncated) -> None
    end_episode() -> None
    save(path) -> None

Keeping the validation here means a bug inside a learner (for example a
network choosing a masked action) is reported with a clear message at the
agent, before it can corrupt a replay buffer or reach the environment.
"""

import numpy as np

from src.environment.state import (
    XAI_BLOCKS,
    layout_size,
    remove_blocks,
    zero_blocks,
)


LEARNER_METHODS = ("select_action", "observe", "end_episode", "save")


def _is_integer(value):

    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, np.integer))
    )


class BaseAgent:
    """Common state, mask and action handling. Subclasses set the role text."""

    key = None                 # "feature_agent" or "augmentation_agent"
    role = ""
    local_objective = ""
    block_meaning = {}         # state block name -> one-line meaning

    def __init__(self, action_space, state_layout, learner=None):

        self.action_space = action_space

        self.state_layout = dict(state_layout)

        self.state_dim = layout_size(self.state_layout)

        self.learner = None

        if learner is not None:

            self.set_learner(learner)

    # -- learner -----------------------------------------------------------

    def set_learner(self, learner):
        """Attach the object that does the learning (DQN, PPO, random...)."""

        missing = [
            name for name in LEARNER_METHODS
            if not callable(getattr(learner, name, None))
        ]

        if missing:

            raise TypeError(
                f"Learner is missing the required method(s): {missing}"
            )

        self.learner = learner

    def _require_learner(self):

        if self.learner is None:

            raise RuntimeError(f"{self.key} has no learner attached")

        return self.learner

    # -- sizes -------------------------------------------------------------

    @property
    def n_actions(self):

        return self.action_space.n_actions

    @property
    def noop_action(self):

        return self.action_space.noop_action

    # -- validation ----------------------------------------------------------

    def check_state(self, state):
        """Return ``state`` as float32 after checking shape and range."""

        state = np.asarray(state, dtype=np.float32)

        if state.shape != (self.state_dim,):

            raise ValueError(
                f"{self.key}: state must have shape ({self.state_dim},), "
                f"got {state.shape}"
            )

        if not np.all(np.isfinite(state)):

            raise ValueError(f"{self.key}: state contains non-finite values")

        if state.min() < 0.0 or state.max() > 1.0:

            raise ValueError(f"{self.key}: state values must lie in [0, 1]")

        return state

    def check_mask(self, mask):
        """Return ``mask`` as a Boolean array with at least one valid action."""

        mask = np.asarray(mask)

        if mask.dtype != bool:

            raise ValueError(f"{self.key}: action mask must be Boolean")

        if mask.shape != (self.n_actions,):

            raise ValueError(
                f"{self.key}: action mask must have shape ({self.n_actions},), "
                f"got {mask.shape}"
            )

        if not mask.any():

            raise ValueError(f"{self.key}: action mask has no valid action")

        return mask

    def valid_actions(self, mask):
        """IDs of the actions the mask allows."""

        return np.flatnonzero(self.check_mask(mask))

    def _check_action(self, action, mask, who):

        if not _is_integer(action):

            raise ValueError(
                f"{self.key}: {who} returned a non-integer action {action!r}"
            )

        action = int(action)

        if not 0 <= action < self.n_actions:

            raise ValueError(
                f"{self.key}: {who} returned action {action}, outside "
                f"[0, {self.n_actions - 1}]"
            )

        if not mask[action]:

            raise ValueError(
                f"{self.key}: {who} chose masked (invalid) action {action}"
            )

        return action

    # -- the learner interface (spec section 8) ------------------------------

    def select_action(self, state, action_mask, *, explore=True):
        """Ask the learner for an action and verify it is allowed."""

        learner = self._require_learner()

        state = self.check_state(state)

        mask = self.check_mask(action_mask)

        action = learner.select_action(state, mask, explore=explore)

        return self._check_action(action, mask, "the learner")

    def observe(self, state, action_mask, action, reward, next_state,
                next_action_mask, terminated, truncated):
        """Validate one transition and pass it to the learner.

        ``reward`` is the SHARED reward. ``terminated`` and ``truncated`` stay
        separate so the learner can bootstrap truncated transitions.
        """

        learner = self._require_learner()

        state = self.check_state(state)

        next_state = self.check_state(next_state)

        mask = self.check_mask(action_mask)

        next_mask = self.check_mask(next_action_mask)

        action = self._check_action(action, mask, "the transition")

        if not np.isfinite(reward):

            raise ValueError(f"{self.key}: reward must be finite")

        learner.observe(
            state, mask, action, float(reward), next_state, next_mask,
            bool(terminated), bool(truncated)
        )

    def end_episode(self):

        self._require_learner().end_episode()

    def save(self, path):

        self._require_learner().save(path)

    # -- state helpers -------------------------------------------------------

    @property
    def xai_blocks(self):
        """State blocks that carry XAI information."""

        return XAI_BLOCKS[self.key]

    def state_without_blocks(self, state, blocks):
        """State with ``blocks`` deleted (shorter vector, or a batch)."""

        return remove_blocks(state, self.state_layout, blocks)

    def state_without_xai(self, state):
        """State with the XAI blocks deleted (Phase 3 No-XAI ablation)."""

        return self.state_without_blocks(state, self.xai_blocks)

    def zero_xai(self, state):
        """State with the XAI blocks set to 0 (same size)."""

        return zero_blocks(state, self.state_layout, self.xai_blocks)

    @property
    def state_dim_without_xai(self):

        removed = sum(
            self.state_layout[b].stop - self.state_layout[b].start
            for b in self.xai_blocks
        )

        return self.state_dim - removed

    # -- description -----------------------------------------------------------

    def spec(self):
        """Plain-dictionary definition of the agent (for reports and logs)."""

        return {
            "agent": self.key,
            "role": self.role,
            "local_objective": self.local_objective,
            "state_dim": self.state_dim,
            "state_blocks": [
                {
                    "name": name,
                    "start": block.start,
                    "stop": block.stop,
                    "size": block.stop - block.start,
                    "meaning": self.block_meaning.get(name, ""),
                    "xai": name in self.xai_blocks,
                }
                for name, block in self.state_layout.items()
            ],
            "n_actions": self.n_actions,
            "noop_action": self.noop_action,
        }
