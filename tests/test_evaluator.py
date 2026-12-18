
import unittest
import numpy as np
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.evaluation.evaluator import (
    evaluate_predictions,
    evaluate_model,
    calculate_average_cumulative_reward
)


class TestEvaluator(unittest.TestCase):

    def setUp(self):
        self.X = np.array([
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 8],
            [8, 9]
        ])

        self.y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    def test_evaluate_predictions(self):
        y_pred = self.y.copy()

        results = evaluate_predictions(
            y_true=self.y,
            y_pred=y_pred,
            execution_time=0.1
        )

        self.assertEqual(results["macro_f1"], 1.0)
        self.assertEqual(results["balanced_accuracy"], 1.0)
        self.assertEqual(results["g_mean"], 1.0)
        self.assertIsNone(results["auc_pr"])
        self.assertEqual(results["execution_time"], 0.1)

    def test_evaluate_predictions_with_scores(self):
        y_pred = self.y.copy()
        y_score = np.array([
            [0.9, 0.1],
            [0.8, 0.2],
            [0.7, 0.3],
            [0.6, 0.4],
            [0.3, 0.7],
            [0.2, 0.8],
            [0.1, 0.9],
            [0.05, 0.95]
        ])

        results = evaluate_predictions(
            self.y,
            y_pred,
            y_score=y_score
        )

        self.assertEqual(results["auc_pr"], 1.0)

    def test_evaluate_model(self):
        model = DecisionTreeClassifier(random_state=42)

        model.fit(self.X, self.y)

        results = evaluate_model(model, self.X, self.y)

        self.assertEqual(results["macro_f1"], 1.0)
        self.assertEqual(results["balanced_accuracy"], 1.0)
        self.assertEqual(results["g_mean"], 1.0)
        self.assertIsNotNone(results["auc_pr"])
        self.assertGreaterEqual(results["execution_time"], 0)


    def test_evaluate_model_without_predict_method(self):
        class InvalidModel:
            pass

        with self.assertRaises(TypeError):
            evaluate_model(InvalidModel(), self.X, self.y)

    def test_average_cumulative_reward_with_negative_values(self):
        rewards = [-10, 0, 10, 20]

        result = calculate_average_cumulative_reward(rewards)

        self.assertEqual(result, 5.0)

    def test_average_cumulative_reward_empty_input(self):
        with self.assertRaises(ValueError):
            calculate_average_cumulative_reward([])

    def test_average_cumulative_reward_invalid_values(self):
        with self.assertRaises(ValueError):
            calculate_average_cumulative_reward([10, np.nan, 20])

    def test_evaluate_model_with_mismatched_lengths(self):
      model = DecisionTreeClassifier(random_state=42)
      model.fit(self.X, self.y)

      with self.assertRaises(ValueError):
        evaluate_model(model, self.X, self.y[:-1])


    def test_evaluate_model_with_decision_function(self):
       model = SVC(kernel="linear", random_state=42)

       model.fit(self.X, self.y)

       results = evaluate_model(model, self.X, self.y)

       self.assertEqual(results["macro_f1"], 1.0)
       self.assertEqual(results["balanced_accuracy"], 1.0)
       self.assertIsNotNone(results["auc_pr"])
       self.assertGreaterEqual(results["execution_time"], 0)


if __name__ == "__main__":
    unittest.main()
