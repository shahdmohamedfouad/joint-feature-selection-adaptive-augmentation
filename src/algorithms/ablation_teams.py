"""Single-agent configurations for the ablation study (Phase 3, Member 3).

* ``JointActionTeam``: ONE PPO agent sees both observations and picks a pair
  of actions from the product space. Same information and actions as the
  two-agent system, so it isolates the effect of splitting into two agents.
* ``OneSideTeam``: only one agent learns; the other always does nothing.
  Shows what each agent contributes.

Both expose the AgentTeam interface.
"""

import os

import numpy as np

from src.agents.team import AGENT_KEYS, AgentTeam
from src.algorithms.ppo import PPOLearner

FS, AUG = AGENT_KEYS


class JointActionTeam(AgentTeam):

    @classmethod
    def create(cls, env, config=None, feature_names=None):
        team = cls.from_env(env, feature_names=feature_names)
        team.n_aug = env.n_augmentation_actions
        team.learner = PPOLearner(
            env.feature_state_dim + env.augmentation_state_dim,
            env.n_feature_actions * env.n_augmentation_actions,
            config, "single_agent")
        return team

    @staticmethod
    def _state(states):
        return np.concatenate([states[FS], states[AUG]])

    @staticmethod
    def _mask(masks):
        return np.outer(masks[FS], masks[AUG]).ravel()

    def encode(self, actions):
        return actions[FS] * self.n_aug + actions[AUG]

    def decode(self, joint):
        fs, aug = divmod(int(joint), self.n_aug)
        return {FS: fs, AUG: aug}

    def select_actions(self, states, masks, *, explore=True):
        return self.decode(self.learner.select_action(
            self._state(states), self._mask(masks), explore=explore))

    def observe(self, states, masks, actions, reward, next_states,
                next_masks, terminated, truncated):
        self.learner.observe(
            self._state(states), self._mask(masks), self.encode(actions), reward,
            self._state(next_states), self._mask(next_masks),
            terminated, truncated)

    def end_episode(self):
        self.learner.end_episode()

    def save(self, directory):
        self.learner.save(os.path.join(directory, "single_agent"))


class OneSideTeam(AgentTeam):

    @classmethod
    def create(cls, env, active, config=None, feature_names=None):
        if active not in AGENT_KEYS:
            raise ValueError(f"active must be one of {AGENT_KEYS}")
        team = cls.from_env(env, feature_names=feature_names)
        team.active = active
        team.idle = AUG if active == FS else FS
        # No-op is the last index of both action spaces
        team.noop = (env.n_augmentation_actions - 1 if active == FS
                     else env.n_features)
        dim, n = ((env.feature_state_dim, env.n_feature_actions) if active == FS
                  else (env.augmentation_state_dim, env.n_augmentation_actions))
        team.learner = PPOLearner(dim, n, config, active)
        return team

    def select_actions(self, states, masks, *, explore=True):
        a = self.learner.select_action(
            states[self.active], masks[self.active], explore=explore)
        return {self.active: a, self.idle: self.noop}

    def observe(self, states, masks, actions, reward, next_states,
                next_masks, terminated, truncated):
        k = self.active
        self.learner.observe(states[k], masks[k], actions[k], reward,
                             next_states[k], next_masks[k], terminated, truncated)

    def end_episode(self):
        self.learner.end_episode()

    def save(self, directory):
        self.learner.save(os.path.join(directory, self.active))
