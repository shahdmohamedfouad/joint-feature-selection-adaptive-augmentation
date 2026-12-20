from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    calculate_auc_pr,
    calculate_g_mean,
    calculate_metrics,
    calculate_per_class_metrics,
)
from src.evaluation.statistics import (
    adjust_pvalues,
    build_pairwise_significance_table,
    build_summary_table,
    friedman_test,
    nemenyi_critical_difference,
    paired_comparison,
    summarize_metric,
)
from src.visualization.templates import (
    build_formatted_comparison_table,
    plot_ablation_heatmap,
    plot_class_distribution,
    plot_critical_difference_diagram,
    plot_feature_vs_performance_tradeoff,
    plot_learning_curves_template,
    plot_method_comparison_bar,
)


class TestDescriptiveAndPairedStatistics(unittest.TestCase):

    def test_summarize_metric(self):
        vals = [0.80, 0.82, 0.84, 0.86, 0.88]
        s = summarize_metric(vals)
        self.assertEqual(s["n"], 5)
        self.assertAlmostEqual(s["mean"], 0.84)
        self.assertAlmostEqual(s["median"], 0.84)
        self.assertAlmostEqual(s["iqr"], 0.04)
        self.assertLess(s["ci_low"], s["mean"])
        self.assertGreater(s["ci_high"], s["mean"])

        with self.assertRaises(ValueError):
            summarize_metric([])

        with self.assertRaises(ValueError):
            summarize_metric([0.5, np.nan])

    def test_paired_comparison_wins_and_pvalues(self):
        a = [0.91, 0.92, 0.90, 0.93, 0.94, 0.95, 0.92, 0.91]
        b = [0.85, 0.86, 0.84, 0.87, 0.88, 0.89, 0.86, 0.85]
        res = paired_comparison(a, b, higher_is_better=True)

        self.assertEqual(res["n"], 8)
        self.assertEqual(res["wins"], 8)
        self.assertEqual(res["ties"], 0)
        self.assertEqual(res["losses"], 0)
        self.assertAlmostEqual(res["mean_diff"], 0.06)
        self.assertAlmostEqual(res["rank_biserial"], 1.0)
        self.assertIsNotNone(res["wilcoxon_p"])
        self.assertLess(res["wilcoxon_p"], 0.05)
        self.assertTrue(res["significant"])

    def test_paired_comparison_lower_is_better(self):
        a = [1.0, 1.2, 1.1, 0.9, 1.0, 1.1]
        b = [2.0, 2.2, 2.1, 1.9, 2.0, 2.1]
        res = paired_comparison(a, b, higher_is_better=False)
        self.assertEqual(res["wins"], 6)
        self.assertEqual(res["losses"], 0)
        self.assertLess(res["mean_diff"], 0.0)
        self.assertAlmostEqual(res["rank_biserial"], 1.0)

    def test_paired_comparison_all_ties(self):
        a = [0.9, 0.9, 0.9]
        res = paired_comparison(a, a)
        self.assertEqual(res["ties"], 3)
        self.assertIsNone(res["wilcoxon_p"])
        self.assertIsNone(res["ttest_p"])
        self.assertFalse(res["significant"])

    def test_adjust_pvalues(self):
        raw = [0.01, 0.04, 0.03, None]
        holm = adjust_pvalues(raw, method="holm")
        bonf = adjust_pvalues(raw, method="bonferroni")
        bh = adjust_pvalues(raw, method="fdr_bh")

        self.assertIsNone(holm[3])
        self.assertAlmostEqual(holm[0], 0.03)
        self.assertAlmostEqual(holm[2], 0.06)
        self.assertAlmostEqual(holm[1], 0.06)

        self.assertAlmostEqual(bonf[0], 0.03)
        self.assertAlmostEqual(bonf[1], 0.12)
        self.assertAlmostEqual(bh[0], 0.03)
        self.assertAlmostEqual(bh[1], 0.04)

    def test_friedman_and_nemenyi(self):
        scores = {
            "PPO": [0.97, 0.75, 0.94, 0.95, 0.88, 0.91],
            "DQN": [0.96, 0.73, 0.92, 0.93, 0.86, 0.89],
            "SMOTE": [0.90, 0.70, 0.89, 0.90, 0.82, 0.85],
            "Baseline": [0.88, 0.68, 0.87, 0.88, 0.80, 0.83],
        }
        res = friedman_test(scores)
        self.assertEqual(res["n_methods"], 4)
        self.assertEqual(res["n_blocks"], 6)
        self.assertLess(res["pvalue"], 0.01)
        self.assertTrue(res["significant"])
        self.assertAlmostEqual(res["average_ranks"]["PPO"], 1.0)
        self.assertAlmostEqual(res["average_ranks"]["Baseline"], 4.0)

        cd = nemenyi_critical_difference(4, 6, alpha=0.05)
        self.assertGreater(cd, 0.0)


class TestStatisticalTableBuilders(unittest.TestCase):

    def setUp(self):
        rows = []
        for ds, offset in (("creditcard", 0.0), ("dry_bean", 0.02)):
            for seed, noise in (
                (42, 0.0),
                (43, 0.005),
                (44, -0.003),
                (45, 0.002),
                (46, 0.004),
                (47, -0.001),
                (48, 0.003),
                (49, -0.002),
            ):
                rows.append({"dataset": ds, "seed": seed, "method": "Baseline", "macro_f1": 0.88 + offset + noise, "balanced_accuracy": 0.85 + offset + noise})
                rows.append({"dataset": ds, "seed": seed, "method": "DQN", "macro_f1": 0.91 + offset + noise, "balanced_accuracy": 0.89 + offset + noise})
                rows.append({"dataset": ds, "seed": seed, "method": "PPO", "macro_f1": 0.92 + offset + noise, "balanced_accuracy": 0.90 + offset + noise})
        self.df = pd.DataFrame(rows)

    def test_summary_and_pairwise_tables(self):
        summary = build_summary_table(
            self.df,
            group_cols=("dataset", "method"),
            metric_cols=("macro_f1", "balanced_accuracy"),
        )
        self.assertEqual(len(summary), 6)
        self.assertIn("macro_f1_mean", summary.columns)
        self.assertIn("macro_f1_std", summary.columns)

        pairwise = build_pairwise_significance_table(
            self.df,
            reference_method="Baseline",
            candidate_methods=["DQN", "PPO"],
            metric="macro_f1",
            correction="holm",
        )
        self.assertEqual(len(pairwise), 4)
        self.assertTrue((pairwise["wins"] == 8).all())
        self.assertTrue(pairwise["significant_adj"].all())

        md = build_formatted_comparison_table(summary, format_type="markdown", metrics=("macro_f1", "balanced_accuracy"))
        latex = build_formatted_comparison_table(summary, format_type="latex", metrics=("macro_f1", "balanced_accuracy"))
        self.assertIn("| dataset | method |", md)
        self.assertIn(r"\begin{tabular}", latex)


class TestMulticlassMetricsSevenClasses(unittest.TestCase):

    def test_seven_class_metrics_and_per_class(self):
        # 7 classes mirroring Dry Bean label structure (0..6)
        y_true = np.array([0, 1, 2, 3, 4, 5, 6] * 3)
        y_pred = y_true.copy()
        y_pred[1] = 0  # one error in class 1

        rng = np.random.default_rng(0)
        y_score = rng.uniform(0.0, 0.2, size=(len(y_true), 7))
        for i, cls in enumerate(y_true):
            y_score[i, cls] += 0.8
        y_score = y_score / y_score.sum(axis=1, keepdims=True)

        metrics = calculate_metrics(y_true, y_pred, y_score=y_score, execution_time=0.25)
        self.assertGreater(metrics["macro_f1"], 0.85)
        self.assertGreater(metrics["balanced_accuracy"], 0.90)
        self.assertGreater(metrics["g_mean"], 0.80)
        self.assertGreater(metrics["auc_pr"], 0.90)

        per_cls = calculate_per_class_metrics(y_true, y_pred, y_score=y_score)
        self.assertEqual(len(per_cls), 7)
        self.assertAlmostEqual(per_cls[1]["recall"], 2 / 3)
        self.assertEqual(per_cls[1]["support"], 3)


class TestVisualizationTemplates(unittest.TestCase):

    def test_all_graph_templates_render_and_save(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            per_class_df = pd.DataFrame([
                {"dataset": "creditcard", "class_id": 0, "class_name": "Normal", "total_count": 283253},
                {"dataset": "creditcard", "class_id": 1, "class_name": "Fraud", "total_count": 473},
                {"dataset": "dry_bean", "class_id": 0, "class_name": "BARBUNYA", "total_count": 1322},
                {"dataset": "dry_bean", "class_id": 1, "class_name": "BOMBAY", "total_count": 522},
                {"dataset": "dry_bean", "class_id": 2, "class_name": "DERMASON", "total_count": 3546},
            ])
            p1 = tmp / "class_dist.png"
            fig1 = plot_class_distribution(per_class_df, out_path=p1)
            plt.close(fig1)
            self.assertTrue(p1.exists())

            summary_df = pd.DataFrame([
                {"dataset": "creditcard", "method": "Baseline", "macro_f1_mean": 0.90, "macro_f1_std": 0.01, "auc_pr_mean": 0.81, "auc_pr_std": 0.02},
                {"dataset": "creditcard", "method": "PPO", "macro_f1_mean": 0.93, "macro_f1_std": 0.01, "auc_pr_mean": 0.85, "auc_pr_std": 0.01},
                {"dataset": "dry_bean", "method": "Baseline", "macro_f1_mean": 0.92, "macro_f1_std": 0.01, "auc_pr_mean": 0.96, "auc_pr_std": 0.01},
                {"dataset": "dry_bean", "method": "PPO", "macro_f1_mean": 0.94, "macro_f1_std": 0.01, "auc_pr_mean": 0.97, "auc_pr_std": 0.01},
            ])
            p2 = tmp / "method_bar.png"
            fig2 = plot_method_comparison_bar(summary_df, metrics=("macro_f1", "auc_pr"), out_path=p2)
            plt.close(fig2)
            self.assertTrue(p2.exists())

            curves = {
                "dry_bean": {
                    "PPO": {"reward": [[-0.02, -0.01, 0.01, 0.02], [-0.03, -0.01, 0.0, 0.015]], "val_f1": [[0.90, 0.91, 0.92, 0.93], [0.89, 0.91, 0.92, 0.925]]},
                    "Random": {"reward": [[-0.02, -0.02, -0.02, -0.02]], "val_f1": [[0.90, 0.90, 0.90, 0.90]]},
                }
            }
            p3 = tmp / "curves.png"
            fig3 = plot_learning_curves_template(curves, window=2, out_path=p3)
            plt.close(fig3)
            self.assertTrue(p3.exists())

            tradeoff_df = pd.DataFrame([
                {"dataset": "dry_bean", "method": "Baseline", "feature_ratio": 1.0, "macro_f1": 0.93, "synthetic_samples": 0},
                {"dataset": "dry_bean", "method": "PPO", "feature_ratio": 0.75, "macro_f1": 0.94, "synthetic_samples": 500},
            ])
            p4 = tmp / "tradeoff.png"
            fig4 = plot_feature_vs_performance_tradeoff(tradeoff_df, out_path=p4)
            plt.close(fig4)
            self.assertTrue(p4.exists())

            p5 = tmp / "cd.png"
            fig5 = plot_critical_difference_diagram({"PPO": 1.3, "DQN": 1.8, "SMOTE": 3.1, "Baseline": 3.8}, cd=1.4, out_path=p5)
            plt.close(fig5)
            self.assertTrue(p5.exists())

            ablation_df = pd.DataFrame(
                {"No-XAI": [-0.012, -0.008], "No-FS": [-0.020, -0.015], "No-AUG": [-0.025, -0.010]},
                index=["creditcard", "dry_bean"],
            )
            p6 = tmp / "ablation.png"
            fig6 = plot_ablation_heatmap(ablation_df, out_path=p6)
            plt.close(fig6)
            self.assertTrue(p6.exists())


if __name__ == "__main__":
    unittest.main()
