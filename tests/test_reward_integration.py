
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from configs import config
from src.environment.reward import reward_components


# Temporary mock for the unfinished state.py module.
# This does NOT modify the actual state.py file.
state_stub = types.ModuleType("src.environment.state")


def fake_build_states(env, shap_scores=None, weak_region_scores=None):
    return {
        "feature_agent": np.zeros(
            env.feature_state_dim, dtype=np.float32
        ),
        "augmentation_agent": np.zeros(
            env.augmentation_state_dim, dtype=np.float32
        )
    }


state_stub.build_states = fake_build_states

# Import the environment while the temporary mock is available.
with patch.dict(sys.modules, {
    "src.environment.state": state_stub
}):
    from src.environment.joint_environment import FeatureAugmentationEnv


class TestRewardIntegration(unittest.TestCase):

    def setUp(self):

        # Small imbalanced binary dataset
        rng = np.random.default_rng(42)

        X_train = rng.normal(size=(10, 4))
        y_train = np.array(
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
        )

        X_val = rng.normal(size=(4, 4))
        y_val = np.array([0, 0, 1, 1])

        self.env = FeatureAugmentationEnv(
            X_train,
            y_train,
            X_val,
            y_val,
            light_mode=True
        )

        self.env.reset(seed=42)

    def test_redundancy_uses_only_added_samples(self):

        original = self.env.X_train_original.copy()

        added = original[[0, 1]].copy()

        self.env.X_train = np.concatenate(
            [original, added],
            axis=0
        )

        self.env.total_synthetic_samples = 2

        with patch(
            "src.environment.joint_environment.redundancy_fn",
            return_value=0.4
        ) as redundancy_mock:

            with patch.object(
                config, "REWARD_MODE", "final"
            ):

                self.env._calculate_reward()

            redundancy_mock.assert_called_once()

            actual_original, actual_added = (
                redundancy_mock.call_args.args
            )

            np.testing.assert_array_equal(
                actual_original, original
            )

            np.testing.assert_array_equal(
                actual_added, added
            )

            self.assertAlmostEqual(
                self.env.redundancy_score, 0.4
            )

    def test_reward_components_receive_correct_values(self):

        self.env.previous_f1 = 0.70
        self.env.current_f1 = 0.80

        self.env.feature_mask = np.array(
            [True, True, False, True]
        )

        self.env.total_synthetic_samples = 2
        self.env.training_time = 0.5

        with patch(
            "src.environment.joint_environment.redundancy_fn",
            return_value=0.25
        ):

            with patch.object(
                config, "REWARD_MODE", "final"
            ):

                with patch(
                    "src.environment.joint_environment.reward_components",
                    wraps=reward_components
                ) as reward_mock:

                    self.env._calculate_reward()

                    reward_mock.assert_called_once()

                    kwargs = reward_mock.call_args.kwargs

                    self.assertEqual(
                        kwargs["previous_f1"], 0.70
                    )

                    self.assertEqual(
                        kwargs["current_f1"], 0.80
                    )

                    self.assertEqual(
                        kwargs["selected_features"], 3
                    )

                    self.assertEqual(
                        kwargs["total_features"], 4
                    )

                    self.assertEqual(
                        kwargs["synthetic_count"], 2
                    )

                    self.assertEqual(
                        kwargs["total_budget"],
                        self.env.initial_budget
                    )

                    self.assertEqual(
                        kwargs["redundancy_score"], 0.25
                    )

                    self.assertEqual(
                        kwargs["training_time"], 0.5
                    )

    def test_environment_returns_correct_final_reward(self):

        self.env.previous_f1 = 0.70
        self.env.current_f1 = 0.80

        self.env.feature_mask = np.array(
            [True, True, False, True]
        )

        self.env.total_synthetic_samples = 2
        self.env.training_time = 0.5

        with patch(
            "src.environment.joint_environment.redundancy_fn",
            return_value=0.25
        ):

            with patch.object(
                config, "REWARD_MODE", "final"
            ):

                actual_reward = self.env._calculate_reward()

        expected = reward_components(
            previous_f1=0.70,
            current_f1=0.80,
            selected_features=3,
            total_features=4,
            synthetic_count=2,
            total_budget=self.env.initial_budget,
            redundancy_score=0.25,
            training_time=0.5
        )

        self.assertAlmostEqual(
            actual_reward,
            expected["reward"]
        )

        self.assertAlmostEqual(
            self.env.reward_components["reward"],
            actual_reward
        )

        self.assertTrue(np.isfinite(actual_reward))

    def test_performance_delta_mode_skips_penalties(self):

        self.env.previous_f1 = 0.70
        self.env.current_f1 = 0.80

        with patch.object(
            config, "REWARD_MODE", "performance_delta"
        ):

            with patch(
                "src.environment.joint_environment.redundancy_fn"
            ) as redundancy_mock:

                actual_reward = self.env._calculate_reward()

                redundancy_mock.assert_not_called()

        self.assertAlmostEqual(actual_reward, 0.10)

        self.assertEqual(
            self.env.reward_components["feature_penalty"],
            0.0
        )

        self.assertEqual(
            self.env.reward_components["sample_penalty"],
            0.0
        )

        self.assertEqual(
            self.env.reward_components["redundancy_penalty"],
            0.0
        )

        self.assertEqual(
            self.env.reward_components["time_penalty"],
            0.0
        )


if __name__ == "__main__":
    unittest.main()
