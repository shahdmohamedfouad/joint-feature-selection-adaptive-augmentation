
import unittest
import numpy as np

from src.evaluation.metrics import (
    calculate_metrics,
    calculate_g_mean,
    calculate_auc_pr
)


class TestEvaluationMetrics(unittest.TestCase):

    def setUp(self):
        self.y_true = np.array([0, 0, 1, 1, 0, 1])
        self.y_pred = np.array([0, 0, 1, 0, 0, 1])
        self.y_score = np.array([0.1, 0.2, 0.9, 0.6, 0.3, 0.8])

    def test_macro_f1(self):
        results = calculate_metrics(
            self.y_true, self.y_pred
        )
        self.assertAlmostEqual(
        results["macro_f1"], 0.8285714285714285
        )

    def test_balanced_accuracy(self):
        results = calculate_metrics(
            self.y_true, self.y_pred
        )
        self.assertAlmostEqual(
            results["balanced_accuracy"], 5 / 6
        )

    def test_g_mean(self):
        result = calculate_g_mean(
            self.y_true, self.y_pred
        )
        self.assertAlmostEqual(
            result, np.sqrt((2 / 3) * 1)
        )

    def test_auc_pr_binary(self):
        result = calculate_auc_pr(
            self.y_true, self.y_score
        )
        self.assertGreaterEqual(result, 0)
        self.assertLessEqual(result, 1)

    def test_metrics_with_execution_time(self):
        results = calculate_metrics(
            self.y_true,
            self.y_pred,
            self.y_score,
            execution_time=1.5
        )

        self.assertAlmostEqual(
            results["execution_time"], 1.5
        )
        self.assertIsNotNone(results["auc_pr"])

    def test_metrics_without_scores(self):
        results = calculate_metrics(
            self.y_true, self.y_pred
        )

        self.assertIsNone(results["auc_pr"])

    def test_multiclass_metrics(self):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 1, 0, 2, 2])

        y_score = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.7, 0.2],
            [0.7, 0.2, 0.1],
            [0.1, 0.2, 0.7],
            [0.1, 0.2, 0.7]
        ])

        results = calculate_metrics(
            y_true, y_pred, y_score
        )

        self.assertGreaterEqual(results["auc_pr"], 0)
        self.assertLessEqual(results["auc_pr"], 1)

    def test_invalid_execution_time(self):
        with self.assertRaises(ValueError):
            calculate_metrics(
                self.y_true,
                self.y_pred,
                execution_time=-1
            )

    def test_invalid_input_lengths(self):
        with self.assertRaises(ValueError):
            calculate_metrics(
                [0, 1], [0]
            )
    def test_missing_predicted_class(self):
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 0, 0])

        results = calculate_metrics(y_true, y_pred)

        self.assertAlmostEqual(results["macro_f1"], 1 / 3)
        self.assertEqual(results["balanced_accuracy"], 0.5)
        self.assertEqual(results["g_mean"], 0.0)

    def test_invalid_auc_pr_shape(self):
        with self.assertRaises(ValueError):
            calculate_auc_pr(
                self.y_true,
                np.array([[0.1, 0.9]])
            )

    def test_invalid_auc_pr_single_class(self):
        with self.assertRaises(ValueError):
            calculate_auc_pr(
                np.array([0, 0, 0]),
                np.array([0.1, 0.2, 0.3])
            )


if __name__ == "__main__":
    unittest.main()
