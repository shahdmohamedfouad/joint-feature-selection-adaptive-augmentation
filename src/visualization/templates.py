"""Comparison table formatters and publication-ready graph templates.

Provides reusable table builders (Markdown, LaTeX, plain text) and Matplotlib
plot templates for Phase 3 experiments across binary and multiclass datasets:
- Class distribution & imbalance profiles
- Grouped method comparison bars (mean +/- std)
- Smoothed RL learning curves across seeds
- Feature-reduction vs performance Pareto scatter plots
- Nemenyi Critical Difference (CD) diagrams
- Ablation delta heatmaps
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_PALETTE = [
    "#1f77b4",  # blue (DQN)
    "#d62728",  # red (PPO)
    "#2ca02c",  # green (Baseline)
    "#ff7f0e",  # orange (SMOTE / Aug)
    "#9467bd",  # purple (Select-then-Aug)
    "#8c564b",  # brown
    "#7f7f7f",  # gray (Random)
    "#17becf",  # cyan
]


def format_mean_std(mean, std, digits=4, latex=False):
    """Format a mean +/- std pair consistently."""

    if mean is None or not np.isfinite(mean):
        return "-"
    std_val = 0.0 if std is None or not np.isfinite(std) else float(std)
    sep = r" $\pm$ " if latex else " ± "
    return f"{float(mean):.{digits}f}{sep}{std_val:.{digits}f}"


def build_formatted_comparison_table(
    summary_df,
    group_col="dataset",
    method_col="method",
    metrics=("macro_f1", "balanced_accuracy", "g_mean", "auc_pr"),
    extra_mean_std_cols=(),
    digits=4,
    format_type="markdown",
    highlight_best=True,
):
    """Format an aggregated summary DataFrame into Markdown, LaTeX, or text.

    Expects ``<metric>_mean`` and ``<metric>_std`` columns as produced by
    ``src.evaluation.statistics.build_summary_table``.
    """

    if not isinstance(summary_df, pd.DataFrame):
        summary_df = pd.DataFrame(summary_df)
    if summary_df.empty:
        raise ValueError("summary_df cannot be empty.")

    format_type = str(format_type).lower().strip()
    if format_type not in ("markdown", "latex", "text", "dataframe"):
        raise ValueError(
            "format_type must be 'markdown', 'latex', 'text', or 'dataframe'."
        )

    all_metrics = list(metrics) + list(extra_mean_std_cols)
    active_metrics = [
        m for m in all_metrics
        if f"{m}_mean" in summary_df.columns
    ]
    if not active_metrics:
        raise ValueError("No '<metric>_mean' columns found in summary_df.")

    is_latex = format_type == "latex"

    # Identify best mean per (group, metric) for optional bolding.
    best_by_group = {}
    if highlight_best:
        if group_col and group_col in summary_df.columns:
            grouped = summary_df.groupby(group_col, sort=False)
        else:
            grouped = [(None, summary_df)]

        for grp_key, grp_df in grouped:
            for m in active_metrics:
                vals = pd.to_numeric(grp_df[f"{m}_mean"], errors="coerce")
                if vals.notna().any():
                    if m in ("execution_time", "fit_time", "total_time"):
                        best_by_group[(grp_key, m)] = float(vals.min())
                    else:
                        best_by_group[(grp_key, m)] = float(vals.max())

    formatted_rows = []
    for _, row in summary_df.iterrows():
        out_row = {}
        grp_val = row[group_col] if group_col and group_col in summary_df.columns else None
        if group_col and group_col in summary_df.columns:
            out_row[group_col] = str(grp_val)
        out_row[method_col] = str(row[method_col])

        for m in active_metrics:
            mean_val = row.get(f"{m}_mean")
            std_val = row.get(f"{m}_std", 0.0)
            cell = format_mean_std(mean_val, std_val, digits=digits, latex=is_latex)

            if (
                highlight_best
                and mean_val is not None
                and np.isfinite(mean_val)
                and (grp_val, m) in best_by_group
                and abs(float(mean_val) - best_by_group[(grp_val, m)]) <= 1e-12
            ):
                if format_type == "markdown":
                    cell = f"**{cell}**"
                elif format_type == "latex":
                    cell = rf"\textbf{{{cell}}}"
            out_row[m] = cell

        formatted_rows.append(out_row)

    out_df = pd.DataFrame(formatted_rows)
    if format_type == "dataframe":
        return out_df

    if format_type == "text":
        return out_df.to_string(index=False)

    if format_type == "markdown":
        headers = list(out_df.columns)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, r in out_df.iterrows():
            lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
        return "\n".join(lines)

    # LaTeX tabular output
    col_spec = "ll" + "c" * len(active_metrics)
    escaped_cols = [c.replace("_", r"\_") for c in out_df.columns]
    lines = [
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\hline",
        " & ".join(escaped_cols) + r" \\",
        r"\hline",
    ]
    for _, r in out_df.iterrows():
        vals = [str(r[c]).replace("_", r"\_") for c in out_df.columns]
        lines.append(" & ".join(vals) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines)


def _save_or_return(fig, out_path, dpi=150):
    fig.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_class_distribution(
    per_class_df,
    out_path=None,
    count_col="total_count",
    log_scale_threshold=50.0,
    title="Class Distribution Across Benchmark Datasets",
):
    """Plot per-class counts for each dataset in a clean multi-panel grid."""

    datasets = list(dict.fromkeys(per_class_df["dataset"].tolist()))
    n_ds = len(datasets)
    if n_ds == 0:
        raise ValueError("per_class_df contains no datasets.")

    ncols = min(2, n_ds)
    nrows = int(np.ceil(n_ds / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.0 * nrows), squeeze=False)

    for idx, ds in enumerate(datasets):
        ax = axes[idx // ncols, idx % ncols]
        sub = per_class_df[per_class_df["dataset"] == ds]
        labels = [
            str(r["class_name"]) if "class_name" in sub.columns else str(r["class_id"])
            for _, r in sub.iterrows()
        ]
        counts = sub[count_col].to_numpy(dtype=float)

        colors = [DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)] for i in range(len(labels))]
        bars = ax.bar(range(len(labels)), counts, color=colors, edgecolor="black", linewidth=0.5)

        ratio = counts.max() / counts.min() if counts.min() > 0 else 1.0
        if ratio >= log_scale_threshold:
            ax.set_yscale("log")
            ax.set_ylabel("Sample Count (log scale)")
        else:
            ax.set_ylabel("Sample Count")

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20 if len(labels) > 3 else 0, ha="right" if len(labels) > 3 else "center")
        ax.set_title(f"{ds} (IR = {ratio:.2f}:1)")
        ax.grid(axis="y", alpha=0.25)

        for bar, cnt in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{int(cnt):,}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for idx in range(n_ds, nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    return _save_or_return(fig, out_path)


def plot_method_comparison_bar(
    summary_df,
    metrics=("macro_f1", "balanced_accuracy", "g_mean", "auc_pr"),
    dataset_col="dataset",
    method_col="method",
    out_path=None,
    title="Method Comparison Across Datasets (mean ± std)",
):
    """Grouped bar chart with error bars across datasets and methods."""

    datasets = list(dict.fromkeys(summary_df[dataset_col].tolist()))
    methods = list(dict.fromkeys(summary_df[method_col].tolist()))
    active_metrics = [m for m in metrics if f"{m}_mean" in summary_df.columns]

    if not active_metrics:
        raise ValueError("No '<metric>_mean' columns found in summary_df.")

    n_metrics = len(active_metrics)
    ncols = min(2, n_metrics)
    nrows = int(np.ceil(n_metrics / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.3 * nrows), squeeze=False)

    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(methods))

    for m_idx, metric in enumerate(active_metrics):
        ax = axes[m_idx // ncols, m_idx % ncols]
        for j, method in enumerate(methods):
            means, stds = [], []
            for ds in datasets:
                match = summary_df[
                    (summary_df[dataset_col] == ds) & (summary_df[method_col] == method)
                ]
                if match.empty:
                    means.append(0.0)
                    stds.append(0.0)
                else:
                    means.append(float(match.iloc[0][f"{metric}_mean"]))
                    stds.append(float(match.iloc[0].get(f"{metric}_std", 0.0)))

            offset = (j - (len(methods) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=method,
                color=DEFAULT_PALETTE[j % len(DEFAULT_PALETTE)],
            )

        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(metric.replace("_", " ").upper())
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", alpha=0.25)
        if m_idx == 0:
            ax.legend(fontsize=8, ncol=min(3, len(methods)))

    for idx in range(n_metrics, nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    return _save_or_return(fig, out_path)


def _moving_average(values, window):
    arr = np.asarray(values, dtype=float)
    if window <= 1 or len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def plot_learning_curves_template(
    curves_by_dataset,
    window=20,
    out_path=None,
    title="Training Learning Curves (Smoothed Mean ± Std Across Seeds)",
):
    """Plot smoothed cumulative reward & validation F1 curves across datasets.

    Parameters
    ----------
    curves_by_dataset : dict
        Nested mapping ``{dataset: {method: {"reward": [[...], ...], "val_f1": [[...], ...]}}}``
        where each inner list contains one trajectory per seed.
    """

    datasets = list(curves_by_dataset.keys())
    if not datasets:
        raise ValueError("curves_by_dataset cannot be empty.")

    fig, axes = plt.subplots(
        len(datasets), 2, figsize=(12.5, 4.0 * len(datasets)), squeeze=False
    )

    for row_idx, ds in enumerate(datasets):
        methods = list(curves_by_dataset[ds].keys())
        for col_idx, (metric_key, metric_label) in enumerate((
            ("reward", "Cumulative Shared Reward"),
            ("val_f1", "Best Validation Macro-F1"),
        )):
            ax = axes[row_idx, col_idx]
            for m_idx, method in enumerate(methods):
                seed_series = curves_by_dataset[ds][method].get(metric_key, [])
                if not seed_series:
                    continue
                min_len = min(len(s) for s in seed_series)
                if min_len == 0:
                    continue
                smoothed = np.vstack([
                    _moving_average(s[:min_len], window) for s in seed_series
                ])
                x = np.arange(smoothed.shape[1]) + (min_len - smoothed.shape[1])
                mean_curve = smoothed.mean(axis=0)
                std_curve = smoothed.std(axis=0)

                color = DEFAULT_PALETTE[m_idx % len(DEFAULT_PALETTE)]
                ax.plot(x, mean_curve, label=method, color=color, linewidth=1.8)
                ax.fill_between(
                    x,
                    mean_curve - std_curve,
                    mean_curve + std_curve,
                    color=color,
                    alpha=0.18,
                )

            ax.set_title(f"{ds} — {metric_label}")
            ax.set_xlabel("Episode")
            ax.set_ylabel(metric_label)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    return _save_or_return(fig, out_path)


def plot_feature_vs_performance_tradeoff(
    df,
    feature_ratio_col="feature_ratio",
    score_col="macro_f1",
    method_col="method",
    dataset_col="dataset",
    size_col="synthetic_samples",
    out_path=None,
    title="Feature Reduction vs. Classification Performance Trade-off",
):
    """Scatter plot showing selected feature ratio against performance."""

    datasets = list(dict.fromkeys(df[dataset_col].tolist()))
    methods = list(dict.fromkeys(df[method_col].tolist()))
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(5.5 * len(datasets), 4.5), squeeze=False
    )

    for idx, ds in enumerate(datasets):
        ax = axes[0, idx]
        sub = df[df[dataset_col] == ds]
        for m_idx, method in enumerate(methods):
            msub = sub[sub[method_col] == method]
            if msub.empty:
                continue
            sizes = 80.0
            if size_col in msub.columns:
                raw_sizes = msub[size_col].to_numpy(dtype=float)
                max_s = max(float(np.max(raw_sizes)), 1.0)
                sizes = 60.0 + 180.0 * (raw_sizes / max_s)

            ax.scatter(
                msub[feature_ratio_col],
                msub[score_col],
                s=sizes,
                label=method,
                color=DEFAULT_PALETTE[m_idx % len(DEFAULT_PALETTE)],
                alpha=0.85,
                edgecolors="black",
                linewidth=0.6,
            )

        ax.set_title(ds)
        ax.set_xlabel("Selected Feature Ratio")
        ax.set_ylabel(score_col.replace("_", " ").title())
        ax.set_xlim(0.0, 1.05)
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    return _save_or_return(fig, out_path)


def plot_critical_difference_diagram(
    avg_ranks,
    cd,
    out_path=None,
    title="Nemenyi Critical Difference Diagram (alpha = 0.05)",
):
    """Plot a Demšar Critical Difference (CD) diagram from average ranks."""

    if not avg_ranks or len(avg_ranks) < 2:
        raise ValueError("avg_ranks must contain at least 2 methods.")

    sorted_items = sorted(avg_ranks.items(), key=lambda kv: kv[1])
    k = len(sorted_items)

    fig, ax = plt.subplots(figsize=(9.0, max(3.2, 0.55 * k + 1.4)))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0, k + 2.2)
    ax.axis("off")

    axis_y = k + 1.0
    ax.plot([1, k], [axis_y, axis_y], color="black", linewidth=1.2)
    for tick in range(1, k + 1):
        ax.plot([tick, tick], [axis_y - 0.12, axis_y + 0.12], color="black", linewidth=1.0)
        ax.text(tick, axis_y + 0.22, str(tick), ha="center", va="bottom", fontsize=9)

    # CD bar above axis
    cd_start = 1.0
    cd_end = min(float(k), cd_start + float(cd))
    ax.plot([cd_start, cd_end], [axis_y + 0.85, axis_y + 0.85], color="#d62728", linewidth=2.5)
    ax.plot([cd_start, cd_start], [axis_y + 0.72, axis_y + 0.98], color="#d62728", linewidth=1.5)
    ax.plot([cd_end, cd_end], [axis_y + 0.72, axis_y + 0.98], color="#d62728", linewidth=1.5)
    ax.text((cd_start + cd_end) / 2.0, axis_y + 1.02, f"CD = {cd:.3f}", ha="center", va="bottom", fontsize=9, color="#d62728")

    # Left and right split labels
    mid = k // 2
    for idx, (name, rank) in enumerate(sorted_items):
        y_pos = k - idx * 0.75
        ax.plot([rank, rank], [axis_y, y_pos], color="gray", linestyle=":", linewidth=1.0)
        if idx < mid:
            ax.plot([rank, 0.8], [y_pos, y_pos], color="black", linewidth=0.9)
            ax.text(0.75, y_pos, f"{name} ({rank:.2f})", ha="right", va="center", fontsize=9)
        else:
            ax.plot([rank, k + 0.2], [y_pos, y_pos], color="black", linewidth=0.9)
            ax.text(k + 0.25, y_pos, f"({rank:.2f}) {name}", ha="left", va="center", fontsize=9)

    # Draw cliques where |rank_j - rank_i| <= cd
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and (sorted_items[j + 1][1] - sorted_items[i][1]) <= cd + 1e-12:
            j += 1
        if j > i:
            is_subset = any(i >= ci and j <= cj for ci, cj in cliques)
            if not is_subset:
                cliques.append((i, j))

    for c_idx, (ci, cj) in enumerate(cliques):
        bar_y = axis_y - 0.35 - 0.22 * c_idx
        ax.plot(
            [sorted_items[ci][1], sorted_items[cj][1]],
            [bar_y, bar_y],
            color="black",
            linewidth=3.0,
        )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    return _save_or_return(fig, out_path)


def plot_ablation_heatmap(
    ablation_df,
    out_path=None,
    title="Ablation Study: Delta Macro-F1 vs. Full System",
):
    """Plot a dataset x ablation matrix heatmap of metric deltas."""

    if not isinstance(ablation_df, pd.DataFrame) or ablation_df.empty:
        raise ValueError("ablation_df must be a non-empty DataFrame.")

    fig, ax = plt.subplots(
        figsize=(max(6.0, 1.4 * ablation_df.shape[1]), max(3.5, 0.8 * ablation_df.shape[0] + 1.5))
    )
    values = ablation_df.to_numpy(dtype=float)
    vmax = max(float(np.max(np.abs(values))), 1e-4)

    im = ax.imshow(values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(ablation_df.shape[1]))
    ax.set_xticklabels(ablation_df.columns, rotation=25, ha="right")
    ax.set_yticks(range(ablation_df.shape[0]))
    ax.set_yticklabels(ablation_df.index)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:+.4f}", ha="center", va="center", fontsize=9, color="black")

    fig.colorbar(im, ax=ax, label="Delta Score")
    ax.set_title(title, fontsize=12, fontweight="bold")
    return _save_or_return(fig, out_path)
