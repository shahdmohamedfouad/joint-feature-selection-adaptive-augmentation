import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.utils import data_loader
from src.utils.imbalance import (
    analyze_class_distribution,
    analyze_dataset_imbalance,
    classify_imbalance_severity,
    compute_augmentation_budget,
)


class TestDataLoaderContract(unittest.TestCase):

    def test_resolve_name_aliases(self):
        self.assertEqual(data_loader._resolve_name("wdbc"), "wdbc")
        self.assertEqual(data_loader._resolve_name("breast_cancer"), "wdbc")
        self.assertEqual(data_loader._resolve_name("diabetes"), "diabetes")
        self.assertEqual(data_loader._resolve_name("pima"), "diabetes")
        self.assertEqual(data_loader._resolve_name("creditcard"), "creditcard")
        self.assertEqual(data_loader._resolve_name("fraud"), "creditcard")
        self.assertEqual(data_loader._resolve_name("credit-card"), "creditcard")
        self.assertEqual(data_loader._resolve_name("dry_bean"), "dry_bean")
        self.assertEqual(data_loader._resolve_name("drybean"), "dry_bean")

        with self.assertRaises(ValueError):
            data_loader._resolve_name("unknown_dataset")

    def test_no_leakage_and_duplicate_removal_creditcard_schema(self):
        rng = np.random.default_rng(42)
        n_normal = 90
        n_fraud = 10
        cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

        X_norm = rng.normal(loc=0.0, scale=1.0, size=(n_normal, 30))
        X_fraud = rng.normal(loc=3.0, scale=1.0, size=(n_fraud, 30))
        X_all = np.vstack([X_norm, X_fraud])
        y_all = np.array([0] * n_normal + [1] * n_fraud)

        df = pd.DataFrame(X_all, columns=cols)
        df["Class"] = y_all
        # Inject an exact duplicate row and one missing value.
        df.loc[5, "V1"] = np.nan
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            proc_dir = tmp / "processed"
            p3_dir = tmp / "processed_phase3"
            raw_dir.mkdir(parents=True)
            df.to_csv(raw_dir / "creditcard.csv", index=False)

            with (
                patch.object(data_loader, "DATA_DIR", raw_dir),
                patch.object(data_loader, "PROCESSED_DIR", proc_dir),
                patch.object(data_loader, "PHASE3_PROCESSED_DIR", p3_dir),
            ):
                loaded = data_loader.load_dataset("creditcard", seed=42, allow_processed_fallback=False)

                # Duplicate was removed: 101 rows -> 100 rows (70/15/15)
                self.assertEqual(len(loaded["X_train"]), 70)
                self.assertEqual(len(loaded["X_val"]), 15)
                self.assertEqual(len(loaded["X_test"]), 15)
                self.assertEqual(len(loaded["feature_names"]), 30)

                for split in ("train", "val", "test"):
                    X_s = loaded[f"X_{split}"]
                    y_s = loaded[f"y_{split}"]
                    self.assertTrue(np.isfinite(X_s).all())
                    self.assertEqual(set(np.unique(y_s)), {0, 1})

                # Training features must be standardized on train only (~0 mean, ~1 std).
                self.assertLess(np.max(np.abs(loaded["X_train"].mean(axis=0))), 1e-10)

                npz_path = data_loader.save_processed("creditcard", seed=42, export_csv=True)
                self.assertTrue(npz_path.exists())
                self.assertTrue(npz_path.with_suffix(".json").exists())

                reloaded = data_loader.load_processed("creditcard", seed=42)
                np.testing.assert_allclose(reloaded["X_train"], loaded["X_train"])
                np.testing.assert_array_equal(reloaded["y_test"], loaded["y_test"])

    def test_multiclass_dry_bean_schema_and_imputation_isolation(self):
        rng = np.random.default_rng(7)
        classes = ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"]
        rows = []
        for idx, cls_name in enumerate(classes):
            feats = rng.normal(loc=idx * 2.0, scale=0.5, size=(20, 16))
            for r in feats:
                rows.append(list(r) + [cls_name])

        cols = [f"F{i}" for i in range(16)] + ["Class"]
        df = pd.DataFrame(rows, columns=cols)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            raw_sub = raw_dir / "dry_bean_extracted" / "DryBeanDataset"
            raw_sub.mkdir(parents=True)
            df.to_excel(raw_sub / "Dry_Bean_Dataset.xlsx", index=False)

            with (
                patch.object(data_loader, "DATA_DIR", raw_dir),
                patch.object(data_loader, "PROCESSED_DIR", tmp / "processed"),
                patch.object(data_loader, "PHASE3_PROCESSED_DIR", tmp / "processed_phase3"),
            ):
                loaded = data_loader.load_dataset("dry_bean", seed=42, allow_processed_fallback=False)
                self.assertEqual(loaded["X_train"].shape[1], 16)
                for split in ("train", "val", "test"):
                    self.assertEqual(set(np.unique(loaded[f"y_{split}"])), set(range(7)))
                    self.assertTrue(np.isfinite(loaded[f"X_{split}"]).all())

                # Verify determinism for fixed seed.
                loaded_again = data_loader.load_dataset("dry_bean", seed=42, allow_processed_fallback=False)
                np.testing.assert_allclose(loaded["X_train"], loaded_again["X_train"])
                np.testing.assert_array_equal(loaded["y_val"], loaded_again["y_val"])

    def test_phase3_processed_archives_present_and_valid(self):
        for name, expected_shapes, expected_classes in (
            ("creditcard", {"train": (198608, 30), "val": (42559, 30), "test": (42559, 30)}, [0, 1]),
            ("dry_bean", {"train": (9480, 16), "val": (2031, 16), "test": (2032, 16)}, list(range(7))),
        ):
            npz_path = data_loader._processed_path(name, 42).with_suffix(".npz")
            if not npz_path.exists():
                self.skipTest(f"Processed archive not present: {npz_path}")

            data = data_loader.load_processed(name, seed=42)
            for split, shape in expected_shapes.items():
                self.assertEqual(data[f"X_{split}"].shape, shape)
                self.assertTrue(np.isfinite(data[f"X_{split}"]).all())
                self.assertEqual(np.unique(data[f"y_{split}"]).tolist(), expected_classes)

            # Verify training standardization.
            self.assertLess(float(np.max(np.abs(data["X_train"].mean(axis=0)))), 1e-6)


class TestImbalanceAnalysis(unittest.TestCase):

    def test_analyze_class_distribution_multiclass(self):
        y = np.array([0] * 10 + [1] * 2 + [2] * 8)
        info = analyze_class_distribution(y)

        self.assertEqual(info["n_samples"], 20)
        self.assertEqual(info["n_classes"], 3)
        self.assertEqual(info["majority_class"], 0)
        self.assertEqual(info["minority_class"], 1)
        self.assertAlmostEqual(info["imbalance_ratio"], 5.0)
        self.assertAlmostEqual(info["minority_share"], 0.1)
        self.assertEqual(info["severity"], "moderate")
        self.assertGreater(info["normalized_entropy"], 0.0)
        self.assertLess(info["normalized_entropy"], 1.0)

    def test_severity_buckets(self):
        self.assertEqual(classify_imbalance_severity(1.5), "low")
        self.assertEqual(classify_imbalance_severity(6.8), "moderate")
        self.assertEqual(classify_imbalance_severity(25.0), "high")
        self.assertEqual(classify_imbalance_severity(598.8), "extreme")

    def test_compute_augmentation_budget_matches_env_formula(self):
        y_train = np.array([0] * 100 + [1] * 20 + [2] * 50)
        budget = compute_augmentation_budget(y_train, ratios=(0.05, 0.10, 0.20))

        self.assertEqual(budget["majority_count"], 100)
        self.assertEqual(budget["class_budgets"], {0: 0, 1: 80, 2: 50})
        self.assertEqual(budget["total_budget"], 130)
        self.assertEqual(budget["nominal_amounts"][0.05], 7)
        self.assertEqual(budget["nominal_amounts"][0.10], 13)
        self.assertEqual(budget["nominal_amounts"][0.20], 26)

    def test_analyze_dataset_imbalance_with_mock_data(self):
        mock_data = {
            "X_train": np.zeros((70, 4)),
            "y_train": np.array([0] * 50 + [1] * 20),
            "X_val": np.zeros((15, 4)),
            "y_val": np.array([0] * 11 + [1] * 4),
            "X_test": np.zeros((15, 4)),
            "y_test": np.array([0] * 11 + [1] * 4),
            "feature_names": ["a", "b", "c", "d"],
        }
        report = analyze_dataset_imbalance("creditcard", seed=42, data=mock_data)
        self.assertEqual(report["dataset"], "creditcard")
        self.assertEqual(report["n_classes"], 2)
        self.assertEqual(report["augmentation_budget"]["total_budget"], 30)
        self.assertLess(report["stratification_max_drift"], 0.02)


if __name__ == "__main__":
    unittest.main()
