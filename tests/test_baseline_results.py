
import csv
import json
import unittest
from pathlib import Path


class TestBaselineResults(unittest.TestCase):

    RESULTS_DIR = Path("results/metrics")

    def test_csv_exists(self):
        self.assertTrue(
            (self.RESULTS_DIR / "baseline_results.csv").exists()
        )

    def test_json_exists(self):
        self.assertTrue(
            (self.RESULTS_DIR / "baseline_results.json").exists()
        )

    def test_csv_contains_expected_rows(self):
        path = self.RESULTS_DIR / "baseline_results.csv"

        with path.open(encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))

        # 2 datasets * 4 models * 3 seeds
        self.assertEqual(len(rows), 24)

    def test_json_structure(self):
        path = self.RESULTS_DIR / "baseline_results.json"

        with path.open(encoding="utf-8") as file:
            data = json.load(file)

        self.assertEqual(data["evaluation_split"], "validation")
        self.assertEqual(data["seeds"], [42, 43, 44])
        self.assertEqual(len(data["summary"]), 8)
        self.assertEqual(len(data["individual_runs"]), 24)

    def test_summary_contains_all_metrics(self):
        path = self.RESULTS_DIR / "baseline_results.json"

        with path.open(encoding="utf-8") as file:
            data = json.load(file)

        expected_metrics = [
            "macro_f1",
            "balanced_accuracy",
            "g_mean",
            "auc_pr",
            "execution_time"
        ]

        for record in data["summary"]:
            for metric in expected_metrics:
                self.assertIn(f"{metric}_mean", record)
                self.assertIn(f"{metric}_std", record)


if __name__ == "__main__":
    unittest.main()
