
import unittest
import numpy as np

from src.evaluation.baselines import (
    run_baselines,
    _random_oversample
)


class TestBaselines(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)

        X_train = rng.normal(size=(100, 6))
        y_train = np.array([0] * 70 + [1] * 30)

        X_val = rng.normal(size=(30, 6))
        y_val = np.array([0] * 20 + [1] * 10)

        self.data = {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_val.copy(),
            "y_test": y_val.copy(),
            "feature_names": [
                f"feature_{i}" for i in range(6)
            ]
        }

    def test_all_baselines_run(self):
        results = run_baselines(
            self.data,
            n_estimators=10,
            k_features=3
        )

        expected = {
            "random_forest",
            "class_weighted_random_forest",
            "random_oversampling_random_forest",
            "feature_selection_random_forest"
        }

        self.assertEqual(set(results.keys()), expected)

    def test_metrics_are_returned(self):
        results = run_baselines(
            self.data,
            n_estimators=10,
            k_features=3
        )

        expected_metrics = {
            "macro_f1",
            "balanced_accuracy",
            "g_mean",
            "auc_pr",
            "execution_time"
        }

        for metrics in results.values():
            self.assertEqual(
                set(metrics.keys()),
                expected_metrics
            )

            self.assertGreaterEqual(metrics["macro_f1"], 0)
            self.assertLessEqual(metrics["macro_f1"], 1)

            self.assertGreaterEqual(
                metrics["balanced_accuracy"], 0
            )

            self.assertGreaterEqual(metrics["g_mean"], 0)
            self.assertGreaterEqual(metrics["auc_pr"], 0)
            self.assertGreaterEqual(metrics["execution_time"], 0)

    def test_random_oversampling_balances_classes(self):
        X = self.data["X_train"]
        y = self.data["y_train"]

        X_resampled, y_resampled = _random_oversample(
            X, y, random_state=42
        )

        _, counts = np.unique(
            y_resampled,
            return_counts=True
        )

        self.assertEqual(counts[0], counts[1])
        self.assertEqual(len(X_resampled), len(y_resampled))

    def test_oversampling_is_reproducible(self):
        X = self.data["X_train"]
        y = self.data["y_train"]

        X1, y1 = _random_oversample(X, y, random_state=42)
        X2, y2 = _random_oversample(X, y, random_state=42)

        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_invalid_evaluation_split(self):
        with self.assertRaises(ValueError):
            run_baselines(
                self.data,
                eval_split="training"
            )

    def test_missing_dataset_key(self):
        invalid_data = self.data.copy()
        del invalid_data["X_train"]

        with self.assertRaises(ValueError):
            run_baselines(invalid_data)

    def test_invalid_feature_dimensions(self):
        invalid_data = self.data.copy()
        invalid_data["X_val"] = np.ones((30, 5))

        with self.assertRaises(ValueError):
            run_baselines(invalid_data)

    def test_invalid_estimators(self):
        with self.assertRaises(ValueError):
            run_baselines(
                self.data,
                n_estimators=0
            )


if __name__ == "__main__":
    unittest.main()
