
import unittest

from src.evaluation.comparison import compare_results


class TestComparison(unittest.TestCase):

    def setUp(self):
        self.baselines = {
            "random_forest": {
                "macro_f1": 0.90,
                "execution_time": 0.20
            },
            "oversampling": {
                "macro_f1": 0.95,
                "execution_time": 0.25
            }
        }

        self.rl_results = {
            "DQN": {
                "macro_f1": 0.92,
                "execution_time": 0.30
            }
        }

    def test_baselines_only(self):
        results = compare_results(self.baselines)

        self.assertEqual(len(results), 2)

    def test_combine_baselines_and_rl(self):
        results = compare_results(
            self.baselines,
            self.rl_results
        )

        self.assertEqual(len(results), 3)

    def test_sort_by_macro_f1(self):
        results = compare_results(
            self.baselines,
            self.rl_results
        )

        self.assertEqual(results[0]["model"], "oversampling")

    def test_sort_by_execution_time(self):
        results = compare_results(
            self.baselines,
            self.rl_results,
            sort_by="execution_time"
        )

        self.assertEqual(results[0]["model"], "random_forest")

    def test_empty_results(self):
        with self.assertRaises(ValueError):
            compare_results({})

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            compare_results("invalid")

    def test_duplicate_model_names(self):
        with self.assertRaises(ValueError):
            compare_results(
                self.baselines,
                {"random_forest": {"macro_f1": 0.8}}
            )

    def test_missing_sort_metric(self):
        with self.assertRaises(ValueError):
            compare_results(
                self.baselines,
                sort_by="unknown_metric"
            )


if __name__ == "__main__":
    unittest.main()
