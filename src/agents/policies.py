"""Simple learners that follow the learner interface of spec section 8.

``RandomMaskedLearner`` picks uniformly among the VALID actions and learns
nothing. It has two uses: it lets the agents and the environment be tested
together before DQN / PPO exist, and its results are a sanity floor that any
trained policy should beat.
"""

import json
import os

import numpy as np


class RandomMaskedLearner:

    def __init__(self, seed=None):

        self.seed = seed

        self.rng = np.random.default_rng(seed)

    def select_action(self, state, action_mask, *, explore=True):
        """Uniform over valid actions (``explore`` makes no difference)."""

        valid = np.flatnonzero(action_mask)

        return int(self.rng.choice(valid))

    def observe(self, state, action_mask, action, reward, next_state,
                next_action_mask, terminated, truncated):

        return None                              # nothing to learn

    def end_episode(self):

        return None

    def save(self, path):
        """Write a small JSON file with the settings that recreate this learner."""

        folder = os.path.dirname(os.fspath(path))

        if folder:

            os.makedirs(folder, exist_ok=True)

        with open(path, "w", encoding="utf-8") as handle:

            json.dump(
                {"learner": "RandomMaskedLearner", "seed": self.seed}, handle
            )
