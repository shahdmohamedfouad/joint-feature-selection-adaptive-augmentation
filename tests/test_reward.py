
import unittest
import numpy as np

from src.environment.reward import (
    reward_components,
    calculate_reward,
    redundancy_fn,
    get_weights
)


class TestRewardComponents(unittest.TestCase):

    def test_reward_calculation(self):
        """Check the complete reward formula."""

        result = reward_components(
            previous_f1=0.70,
            current_f1=0.80,
            selected_features=5,
            total_features=10,
            synthetic_count=20,
            total_budget=100,
            redundancy_score=0.50,
            training_time=0.20
        )

        # F1 improvement = 0.10
        # Feature penalty = 0.001 * 5/10 = 0.0005
        # Sample penalty = 0.001 * 20/100 = 0.0002
        # Redundancy penalty = 0.001 * 0.5 = 0.0005
        # Time penalty = 0 because its configured weight is 0

        expected_reward = 0.10 - 0.0005 - 0.0002 - 0.0005

        self.assertAlmostEqual(
            result["reward"],
            expected_reward,
            places=8
        )

        self.assertAlmostEqual(result["f1_delta"], 0.10)
        self.assertAlmostEqual(result["feature_penalty"], 0.0005)
        self.assertAlmostEqual(result["sample_penalty"], 0.0002)
        self.assertAlmostEqual(result["redundancy_penalty"], 0.0005)
        self.assertAlmostEqual(result["time_penalty"], 0.0)

    def test_no_improvement(self):
        """Reward should be negative when there is no F1 improvement
        and penalties are applied.
        """

        result = reward_components(
            previous_f1=0.80,
            current_f1=0.80,
            selected_features=10,
            total_features=10,
            synthetic_count=0,
            total_budget=100,
            redundancy_score=0.0,
            training_time=0.1
        )

        self.assertLess(result["reward"], 0)

    def test_calculate_reward_matches_components(self):
        """calculate_reward should return the same scalar reward."""

        arguments = {
            "previous_f1": 0.70,
            "current_f1": 0.85,
            "selected_features": 6,
            "total_features": 10,
            "synthetic_count": 10,
            "total_budget": 100,
            "redundancy_score": 0.30,
            "training_time": 0.1
        }

        expected = reward_components(**arguments)["reward"]
        actual = calculate_reward(**arguments)

        self.assertAlmostEqual(actual, expected, places=10)

    def test_reward_is_finite(self):
        """The calculated reward must be a finite number."""

        result = reward_components(
            previous_f1=0.60,
            current_f1=0.75,
            selected_features=4,
            total_features=8,
            synthetic_count=5,
            total_budget=50,
            redundancy_score=0.2,
            training_time=0.1
        )

        self.assertTrue(np.isfinite(result["reward"]))

    def test_zero_denominators(self):
        """Zero budget and zero features should not cause division errors."""

        result = reward_components(
            previous_f1=0.70,
            current_f1=0.80,
            selected_features=5,
            total_features=0,
            synthetic_count=10,
            total_budget=0,
            redundancy_score=0.5,
            training_time=0.1
        )

        self.assertTrue(np.isfinite(result["reward"]))
        self.assertEqual(result["feature_penalty"], 0.0)
        self.assertEqual(result["sample_penalty"], 0.0)

    def test_negative_f1_delta(self):
        """A decrease in Macro-F1 should produce a negative F1 delta."""

        result = reward_components(
            previous_f1=0.80,
            current_f1=0.70,
            selected_features=0,
            total_features=10,
            synthetic_count=0,
            total_budget=100,
            redundancy_score=0.0,
            training_time=0.1
        )

        self.assertLess(result["f1_delta"], 0)
        self.assertLess(result["reward"], 0)

    def test_penalties_do_not_exceed_their_weights(self):
        """Each penalty should stay within its configured weight."""

        weights = get_weights()

        result = reward_components(
            previous_f1=0.50,
            current_f1=0.90,
            selected_features=10,
            total_features=10,
            synthetic_count=100,
            total_budget=100,
            redundancy_score=1.0,
            training_time=100.0
        )

        self.assertLessEqual(
            result["feature_penalty"],
            weights["feature"]
        )

        self.assertLessEqual(
            result["sample_penalty"],
            weights["sample"]
        )

        self.assertLessEqual(
            result["redundancy_penalty"],
            weights["redundancy"]
        )

        self.assertLessEqual(
            result["time_penalty"],
            weights["time"]
        )

    def test_non_finite_redundancy_is_handled(self):
        """A non-finite redundancy score should not produce invalid reward."""

        result = reward_components(
            previous_f1=0.70,
            current_f1=0.80,
            selected_features=5,
            total_features=10,
            synthetic_count=10,
            total_budget=100,
            redundancy_score=np.nan,
            training_time=0.1
        )

        self.assertTrue(np.isfinite(result["reward"]))
        self.assertEqual(result["redundancy_score"], 0.0)


class TestRedundancyFunction(unittest.TestCase):

    def setUp(self):

        self.X_original = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0]
        ])

    def test_empty_added_samples(self):
        """No added samples should produce zero redundancy."""

        X_added = np.empty((0, 2))

        result = redundancy_fn(
            self.X_original,
            X_added
        )

        self.assertEqual(result, 0.0)

    def test_identical_added_samples(self):
        """Exact copies of original samples should have high redundancy."""

        X_added = np.array([
            [0.0, 0.0],
            [1.0, 0.0]
        ])

        result = redundancy_fn(
            self.X_original,
            X_added
        )

        self.assertAlmostEqual(result, 1.0, places=8)

    def test_distant_added_samples(self):
        """Very distant samples should have zero redundancy after clipping."""

        X_added = np.array([
            [100.0, 100.0],
            [200.0, 200.0]
        ])

        result = redundancy_fn(
            self.X_original,
            X_added
        )

        self.assertEqual(result, 0.0)

    def test_redundancy_is_between_zero_and_one(self):
        """Redundancy score must always be within [0, 1]."""

        X_added = np.array([
            [0.1, 0.1],
            [0.5, 0.5],
            [10.0, 10.0]
        ])

        result = redundancy_fn(
            self.X_original,
            X_added
        )

        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    def test_feature_dimension_mismatch(self):
        """Different feature counts should raise ValueError."""

        X_added = np.array([
            [0.0, 0.0, 1.0]
        ])

        with self.assertRaises(ValueError):
            redundancy_fn(
                self.X_original,
                X_added
            )

    def test_empty_original_dataset(self):
        """An original dataset with fewer than two rows should return zero."""

        X_original = np.empty((0, 2))

        X_added = np.array([
            [0.5, 0.5]
        ])

        result = redundancy_fn(
            X_original,
            X_added
        )

        self.assertEqual(result, 0.0)


if __name__ == "__main__":
    unittest.main()
