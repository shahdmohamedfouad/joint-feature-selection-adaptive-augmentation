"""Evaluate and compare DQN, QMIX, and No-XAI-State ablation across Phase 2 & 3 datasets.

Reads ``final_results.csv`` and ``episodes_*.csv`` from the experiment output
directories, computes descriptive statistics, paired Wilcoxon/t-tests,
Friedman omnibus tests (reusing ``src.evaluation.statistics``), generates
publication-ready figures (reusing ``src.visualization.templates``), and
writes structured summaries for the report.

Usage:
    python -m scripts.evaluate_phase3_dqn_qmix
"""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.statistics import (
    build_pairwise_significance_table,
    build_summary_table,
    friedman_test,
)
from src.visualization.templates import (
    build_formatted_comparison_table,
    plot_ablation_heatmap,
    plot_critical_difference_diagram,
    plot_method_comparison_bar,
)


METRICS = ("macro_f1", "balanced_accuracy", "g_mean", "auc_pr")


def parse_args():

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dqn-dir", default=os.path.join("results", "dqn_tuned"))
    p.add_argument("--qmix-dir", default=os.path.join("results", "qmix"))
    p.add_argument("--dqn-noxai-dir", default=os.path.join("results", "dqn_noxai"))
    p.add_argument("--qmix-noxai-dir", default=os.path.join("results", "qmix_noxai"))
    p.add_argument("--out", default=os.path.join("results", "phase3_dqn_qmix"))
    p.add_argument("--figures-dir", default=os.path.join("docs", "reports", "figures"))
    return p.parse_args()


def _read_csv(path):

    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _load_method_df(folder, method_label):

    rows = _read_csv(os.path.join(folder, "final_results.csv"))
    out = []
    for r in rows:
        item = {
            "dataset": r["dataset"],
            "seed": int(r["seed"]),
            "method": method_label,
            "val_macro_f1": float(r["val_macro_f1"]),
            "selected_features": int(r["selected_features"]),
            "total_features": int(r["total_features"]),
            "synthetic_samples": int(r["synthetic_samples"]),
            "train_time_s": float(r["train_time_s"]),
            "avg_return_first10pct": float(r["avg_return_first10pct"]),
            "avg_return_last10pct": float(r["avg_return_last10pct"]),
            "avg_episode_length": float(r["avg_episode_length"]),
        }
        for m in METRICS:
            item[m] = float(r[f"test_{m}"])
            item[f"baseline_{m}"] = float(r[f"baseline_test_{m}"])
        out.append(item)
    return pd.DataFrame(out)


def _build_baseline_df(ref_df):

    if ref_df.empty:
        return pd.DataFrame()
    dedup = ref_df.drop_duplicates(subset=["dataset", "seed"])
    out = []
    for _, r in dedup.iterrows():
        item = {
            "dataset": r["dataset"],
            "seed": int(r["seed"]),
            "method": "Baseline (No Aug)",
            "val_macro_f1": np.nan,
            "selected_features": int(r["total_features"]),
            "total_features": int(r["total_features"]),
            "synthetic_samples": 0,
            "train_time_s": 0.0,
            "avg_return_first10pct": 0.0,
            "avg_return_last10pct": 0.0,
            "avg_episode_length": 0.0,
        }
        for m in METRICS:
            item[m] = float(r[f"baseline_{m}"])
        out.append(item)
    return pd.DataFrame(out)


def _load_episodes(folder, prefix):

    out = {}
    if not os.path.isdir(folder):
        return out
    for fname in sorted(os.listdir(folder)):
        if not (fname.startswith(f"episodes_{prefix}_") and fname.endswith(".csv")):
            continue
        stem = fname[len(f"episodes_{prefix}_"):-4]
        if "_seed" not in stem:
            continue
        ds, seed_s = stem.rsplit("_seed", 1)
        rows = _read_csv(os.path.join(folder, fname))
        if rows:
            out.setdefault(ds, {})[int(seed_s)] = rows
    return out


def _smooth(values, window=10):

    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def plot_dqn_vs_qmix_learning_curves(dqn_eps, qmix_eps, dqn_nx_eps, qmix_nx_eps, out_path):

    datasets = sorted(set(dqn_eps) | set(qmix_eps))
    if not datasets:
        return

    fig, axes = plt.subplots(len(datasets), 2, figsize=(12, 3.6 * len(datasets)), squeeze=False)
    series_specs = [
        ("DQN (XAI)", dqn_eps, "#1f77b4", "-"),
        ("QMIX (XAI)", qmix_eps, "#d62728", "-"),
        ("DQN (No-XAI)", dqn_nx_eps, "#1f77b4", "--"),
        ("QMIX (No-XAI)", qmix_nx_eps, "#d62728", "--"),
    ]

    for row_idx, ds in enumerate(datasets):
        for col_idx, (metric, title) in enumerate((
            ("cumulative_reward", "Cumulative Shared Reward"),
            ("best_f1", "Best Validation Macro-F1"),
        )):
            ax = axes[row_idx, col_idx]
            for label, src, color, ls in series_specs:
                if ds not in src or not src[ds]:
                    continue
                curves = [
                    [float(r[metric]) for r in rows]
                    for _, rows in sorted(src[ds].items())
                ]
                min_len = min(len(c) for c in curves)
                arr = np.asarray([c[:min_len] for c in curves], dtype=float)
                win = max(3, min(15, min_len // 5))
                sm = np.asarray([_smooth(c, window=win) for c in arr])
                x = np.arange(sm.shape[1]) + (min_len - sm.shape[1])
                mean_c = sm.mean(axis=0)
                std_c = sm.std(axis=0)
                ax.plot(x, mean_c, label=label, color=color, linestyle=ls, linewidth=1.8)
                if ls == "-":
                    ax.fill_between(x, mean_c - std_c, mean_c + std_c, color=color, alpha=0.14)

            ax.set_title(f"{ds.upper()} - {title}")
            ax.set_xlabel("Episode")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)

    fig.suptitle("DQN vs. QMIX Learning Curves & No-XAI Ablation (mean +/- std across seeds)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _df_to_markdown(df):

    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, r in df.iterrows():
        cells = []
        for h in headers:
            v = r[h]
            if isinstance(v, float) and np.isfinite(v):
                cells.append(f"{v:.4f}")
            elif v is None or (isinstance(v, float) and not np.isfinite(v)):
                cells.append("-")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():

    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figures_dir, exist_ok=True)

    df_dqn = _load_method_df(args.dqn_dir, "DQN (Tuned)")
    df_qmix = _load_method_df(args.qmix_dir, "QMIX")
    df_dqn_nx = _load_method_df(args.dqn_noxai_dir, "DQN (No-XAI)")
    df_qmix_nx = _load_method_df(args.qmix_noxai_dir, "QMIX (No-XAI)")

    ref_df = df_dqn if not df_dqn.empty else df_qmix
    df_base = _build_baseline_df(ref_df)

    all_dfs = [d for d in (df_base, df_dqn, df_qmix, df_dqn_nx, df_qmix_nx) if not d.empty]
    if not all_dfs:
        raise SystemExit("No results found to evaluate.")
    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df.to_csv(os.path.join(args.out, "combined_runs.csv"), index=False)

    # 1. Summary table across all methods and datasets
    summary_df = build_summary_table(
        combined_df,
        group_cols=("dataset", "method"),
        metric_cols=METRICS,
    )
    summary_df.to_csv(os.path.join(args.out, "summary_table.csv"), index=False)

    md_table = build_formatted_comparison_table(summary_df, format_type="markdown")

    # 2. Pairwise statistical comparisons vs Baseline and QMIX vs DQN
    sig_frames = []
    if not df_dqn.empty and not df_base.empty:
        sig_dqn = build_pairwise_significance_table(
            pd.concat([df_base, df_dqn], ignore_index=True),
            reference_method="Baseline (No Aug)",
            candidate_methods=("DQN (Tuned)",),
            metric="macro_f1",
            group_col="dataset",
            pair_col="seed",
        )
        sig_frames.append(sig_dqn)
    if not df_qmix.empty and not df_base.empty:
        sig_qmix = build_pairwise_significance_table(
            pd.concat([df_base, df_qmix], ignore_index=True),
            reference_method="Baseline (No Aug)",
            candidate_methods=("QMIX",),
            metric="macro_f1",
            group_col="dataset",
            pair_col="seed",
        )
        sig_frames.append(sig_qmix)
    if not df_dqn.empty and not df_qmix.empty:
        sig_head = build_pairwise_significance_table(
            pd.concat([df_dqn, df_qmix], ignore_index=True),
            reference_method="DQN (Tuned)",
            candidate_methods=("QMIX",),
            metric="macro_f1",
            group_col="dataset",
            pair_col="seed",
        )
        sig_frames.append(sig_head)

    if sig_frames:
        sig_all = pd.concat(sig_frames, ignore_index=True)
        sig_all.to_csv(os.path.join(args.out, "pairwise_significance.csv"), index=False)
    else:
        sig_all = pd.DataFrame()

    # 3. Friedman test across (Baseline, DQN, QMIX)
    main_df = pd.concat([d for d in (df_base, df_dqn, df_qmix) if not d.empty], ignore_index=True)
    friedman_res = None
    if main_df["method"].nunique() >= 3:
        try:
            piv = main_df.pivot(index=["dataset", "seed"], columns="method", values="macro_f1").dropna()
            method_scores = {col: piv[col].to_numpy() for col in piv.columns}
            friedman_res = friedman_test(method_scores)
            with open(os.path.join(args.out, "friedman_test.json"), "w", encoding="utf-8") as fh:
                json.dump(friedman_res, fh, indent=2)
            plot_critical_difference_diagram(
                friedman_res["average_ranks"],
                friedman_res["critical_difference"],
                out_path=os.path.join(args.figures_dir, "phase3_dqn_qmix_cd_diagram.png"),
                title="Nemenyi Critical Difference Diagram (Baseline vs. DQN vs. QMIX, Macro-F1)",
            )
        except Exception as exc:
            print(f"[warn] Friedman test skipped: {exc}")

    # 4. No-XAI Ablation Delta Table
    ablation_rows = []
    for ds in sorted(combined_df["dataset"].unique()):
        for base_lbl, nx_lbl, df_full, df_nx in (
            ("DQN", "DQN (No-XAI)", df_dqn, df_dqn_nx),
            ("QMIX", "QMIX (No-XAI)", df_qmix, df_qmix_nx),
        ):
            sub_f = df_full[df_full["dataset"] == ds] if not df_full.empty else pd.DataFrame()
            sub_n = df_nx[df_nx["dataset"] == ds] if not df_nx.empty else pd.DataFrame()
            if sub_f.empty or sub_n.empty:
                continue
            merged = sub_f.merge(sub_n, on=["dataset", "seed"], suffixes=("_xai", "_noxai"))
            if merged.empty:
                continue
            ablation_rows.append({
                "dataset": ds,
                "algorithm": base_lbl,
                "macro_f1_xai": float(merged["macro_f1_xai"].mean()),
                "macro_f1_noxai": float(merged["macro_f1_noxai"].mean()),
                "macro_f1_delta": float((merged["macro_f1_xai"] - merged["macro_f1_noxai"]).mean()),
                "g_mean_delta": float((merged["g_mean_xai"] - merged["g_mean_noxai"]).mean()),
                "return_last10_xai": float(merged["avg_return_last10pct_xai"].mean()),
                "return_last10_noxai": float(merged["avg_return_last10pct_noxai"].mean()),
                "features_xai": float(merged["selected_features_xai"].mean()),
                "features_noxai": float(merged["selected_features_noxai"].mean()),
            })
    ablation_df = pd.DataFrame(ablation_rows)
    if not ablation_df.empty:
        ablation_df.to_csv(os.path.join(args.out, "ablation_noxai_summary.csv"), index=False)

    # 5. Generate Figures
    if not main_df.empty:
        main_summary = build_summary_table(
            main_df, group_cols=("dataset", "method"), metric_cols=METRICS
        )
        plot_method_comparison_bar(
            main_summary,
            metrics=METRICS,
            out_path=os.path.join(args.figures_dir, "phase3_dqn_qmix_comparison.png"),
            title="Held-Out Test Metrics: Baseline vs. Tuned DQN vs. QMIX (mean +/- std)",
        )

    tuning_png = os.path.join("results", "tuning", "tuning_comparison.png")
    if os.path.exists(tuning_png):
        import shutil
        shutil.copy2(tuning_png, os.path.join(args.figures_dir, "phase3_tuning_comparison.png"))

    if not ablation_df.empty:
        heat = ablation_df.pivot(index="dataset", columns="algorithm", values="macro_f1_delta")
        plot_ablation_heatmap(
            heat,
            out_path=os.path.join(args.figures_dir, "phase3_noxai_ablation_heatmap.png"),
            title="No-XAI-State Ablation: Macro-F1 Gain from XAI State (With XAI minus No-XAI)",
        )

    dqn_eps = _load_episodes(args.dqn_dir, "dqn")
    qmix_eps = _load_episodes(args.qmix_dir, "qmix")
    dqn_nx_eps = _load_episodes(args.dqn_noxai_dir, "dqn_noxai")
    qmix_nx_eps = _load_episodes(args.qmix_noxai_dir, "qmix_noxai")

    plot_dqn_vs_qmix_learning_curves(
        dqn_eps,
        qmix_eps,
        dqn_nx_eps,
        qmix_nx_eps,
        os.path.join(args.figures_dir, "phase3_dqn_qmix_learning_curves.png"),
    )

    # 6. Write machine-generated summary markdown
    report_lines = [
        "# Phase 3 DQN, QMIX & No-XAI-State Evaluation Summary",
        "",
        "## Held-Out Test Performance (mean +/- std across seeds)",
        "",
        md_table,
        "",
    ]
    if not sig_all.empty:
        report_lines += [
            "## Pairwise Significance (Macro-F1)",
            "",
            _df_to_markdown(sig_all),
            "",
        ]
    if friedman_res is not None:
        report_lines += [
            "## Friedman Omnibus Test (Macro-F1 across dataset-seed blocks)",
            "",
            f"- chi2 = {friedman_res['statistic']:.4f}, p = {friedman_res['pvalue']:.4f}, "
            f"blocks = {friedman_res['n_blocks']}, Nemenyi CD = {friedman_res['critical_difference']:.4f}",
            f"- average ranks = {friedman_res['average_ranks']}",
            "",
        ]
    if not ablation_df.empty:
        report_lines += [
            "## No-XAI-State Ablation Summary (With XAI minus No-XAI)",
            "",
            _df_to_markdown(ablation_df),
            "",
        ]

    Path(os.path.join(args.out, "summary.md")).write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    print(f"Saved Phase 3 DQN/QMIX evaluation outputs to {args.out} and figures to {args.figures_dir}")


if __name__ == "__main__":
    main()
