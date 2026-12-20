"""Statistical analysis structure for Phase 3 experiments.

Provides descriptive statistics, paired significance tests (Wilcoxon
signed-rank and paired t-test), effect-size estimators (Cohen's d,
matched-pairs rank-biserial correlation), multi-method omnibus tests
(Friedman test with Nemenyi critical difference), multiple-comparison
p-value adjustments (Holm-Bonferroni, Bonferroni, Benjamini-Hochberg),
and summary/comparison table builders across datasets and seeds.
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats


# Fallback critical values q_alpha / sqrt(2) for Nemenyi two-tailed alpha=0.05
# (Demšar 2006, Table 5(a), k = 2..10). Used only if scipy lacks studentized_range.
_NEMENYI_Q_005_DIV_SQRT2 = {
    2: 1.959964,
    3: 2.343701,
    4: 2.569032,
    5: 2.727774,
    6: 2.849705,
    7: 2.948320,
    8: 3.030879,
    9: 3.101730,
    10: 3.163684,
}


def _to_finite_array(values, name="values"):
    """Validate and convert a sequence of numeric values to a 1D float array."""

    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numbers.")
    return arr


def summarize_metric(values, confidence=0.95, ddof=1):
    """Compute descriptive summary statistics for a 1D numeric sample.

    Returns mean, sample std, median, IQR, min, max, and a t-based
    confidence interval.
    """

    arr = _to_finite_array(values, name="values")
    n = int(len(arr))
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=ddof)) if n > ddof else 0.0
    median = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25, 75])
    iqr = float(q75 - q25)

    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1.")

    if n > 1 and std > 0.0:
        se = std / math.sqrt(n)
        t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
        margin = t_crit * se
        ci_low = mean - margin
        ci_high = mean + margin
    else:
        ci_low = mean
        ci_high = mean

    return {
        "n": n,
        "mean": mean,
        "std": std,
        "median": median,
        "iqr": iqr,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def _safe_wilcoxon(diffs, zero_tol=1e-12):
    """Run two-sided Wilcoxon signed-rank test safely on paired differences."""

    non_zero = diffs[np.abs(diffs) > zero_tol]
    if len(non_zero) < 2:
        return None, None

    try:
        res = stats.wilcoxon(non_zero, zero_method="wilcox", alternative="two-sided")
        stat = float(res.statistic)
        pval = float(res.pvalue)
        if not (math.isfinite(stat) and math.isfinite(pval)):
            return None, None
        return stat, pval
    except Exception:
        return None, None


def _safe_paired_ttest(diffs):
    """Run two-sided paired t-test safely on paired differences."""

    if len(diffs) < 2:
        return None, None
    std = float(np.std(diffs, ddof=1))
    if std <= 1e-15:
        return None, None

    t_stat, p_val = stats.ttest_1samp(diffs, popmean=0.0)
    if not (math.isfinite(t_stat) and math.isfinite(p_val)):
        return None, None
    return float(t_stat), float(p_val)


def _rank_biserial_correlation(diffs, zero_tol=1e-12):
    """Matched-pairs rank-biserial correlation in [-1, 1]."""

    non_zero = diffs[np.abs(diffs) > zero_tol]
    n = len(non_zero)
    if n == 0:
        return 0.0

    ranks = stats.rankdata(np.abs(non_zero))
    total_rank = n * (n + 1) / 2.0
    w_pos = float(np.sum(ranks[non_zero > 0]))
    w_neg = float(np.sum(ranks[non_zero < 0]))
    return float((w_pos - w_neg) / total_rank)


def paired_comparison(
    scores_a,
    scores_b,
    higher_is_better=True,
    alpha=0.05,
    tie_tol=1e-12,
):
    """Compare two paired score vectors (e.g. candidate vs baseline across seeds).

    Differences are computed as ``scores_a - scores_b``; wins/ties/losses are
    oriented according to ``higher_is_better``.
    """

    a = _to_finite_array(scores_a, name="scores_a")
    b = _to_finite_array(scores_b, name="scores_b")

    if len(a) != len(b):
        raise ValueError("scores_a and scores_b must have the same length.")

    raw_diff = a - b
    oriented_diff = raw_diff if higher_is_better else -raw_diff

    wins = int(np.sum(oriented_diff > tie_tol))
    losses = int(np.sum(oriented_diff < -tie_tol))
    ties = int(len(oriented_diff) - wins - losses)

    mean_diff = float(np.mean(raw_diff))
    std_diff = float(np.std(raw_diff, ddof=1)) if len(raw_diff) > 1 else 0.0
    median_diff = float(np.median(raw_diff))

    cohens_d = (
        float(mean_diff / std_diff) if std_diff > 1e-15 else 0.0
    )
    rank_biserial = _rank_biserial_correlation(oriented_diff, zero_tol=tie_tol)

    w_stat, w_p = _safe_wilcoxon(raw_diff, zero_tol=tie_tol)
    t_stat, t_p = _safe_paired_ttest(raw_diff)

    return {
        "n": int(len(a)),
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "median_diff": median_diff,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "ttest_stat": t_stat,
        "ttest_p": t_p,
        "cohens_d": cohens_d,
        "rank_biserial": rank_biserial,
        "significant": (w_p is not None and w_p < alpha),
    }


def adjust_pvalues(pvalues, method="holm"):
    """Adjust p-values for multiple hypothesis testing.

    Supported methods: ``"holm"``, ``"bonferroni"``, ``"fdr_bh"``.
    ``None`` or ``NaN`` entries are preserved as ``None``.
    """

    method = str(method).lower().strip()
    if method not in ("holm", "bonferroni", "fdr_bh"):
        raise ValueError(
            f"Unknown p-value adjustment method: {method!r}. "
            "Use 'holm', 'bonferroni', or 'fdr_bh'."
        )

    out = [None] * len(pvalues)
    valid_indices = [
        i for i, p in enumerate(pvalues)
        if p is not None and math.isfinite(float(p))
    ]
    m = len(valid_indices)
    if m == 0:
        return out

    valid_p = np.array([float(pvalues[i]) for i in valid_indices], dtype=float)
    if np.any((valid_p < 0.0) | (valid_p > 1.0)):
        raise ValueError("All p-values must lie in [0, 1].")

    if method == "bonferroni":
        adjusted = np.minimum(1.0, valid_p * m)
    elif method == "holm":
        order = np.argsort(valid_p)
        sorted_p = valid_p[order]
        scaled = sorted_p * (m - np.arange(m))
        monotonic = np.maximum.accumulate(scaled)
        adjusted = np.empty(m, dtype=float)
        adjusted[order] = np.minimum(1.0, monotonic)
    else:  # fdr_bh
        order = np.argsort(valid_p)
        sorted_p = valid_p[order]
        ranks = np.arange(1, m + 1, dtype=float)
        scaled = sorted_p * (m / ranks)
        monotonic = np.minimum.accumulate(scaled[::-1])[::-1]
        adjusted = np.empty(m, dtype=float)
        adjusted[order] = np.minimum(1.0, monotonic)

    for idx, adj_val in zip(valid_indices, adjusted):
        out[idx] = float(adj_val)
    return out


def nemenyi_critical_difference(n_methods, n_blocks, alpha=0.05):
    """Compute Nemenyi post-hoc Critical Difference (CD).

    CD = q_alpha * sqrt(k * (k + 1) / (6 * N)), where q_alpha is the
    critical value of the Studentized range statistic divided by sqrt(2).
    """

    if n_methods < 2:
        raise ValueError("n_methods must be >= 2.")
    if n_blocks < 1:
        raise ValueError("n_blocks must be >= 1.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1.")

    if hasattr(stats, "studentized_range"):
        q_alpha = float(
            stats.studentized_range.ppf(1.0 - alpha, n_methods, np.inf)
            / math.sqrt(2.0)
        )
    elif alpha == 0.05 and n_methods in _NEMENYI_Q_005_DIV_SQRT2:
        q_alpha = _NEMENYI_Q_005_DIV_SQRT2[n_methods]
    else:
        raise ValueError(
            "scipy.stats.studentized_range is unavailable for this alpha/k."
        )

    return float(q_alpha * math.sqrt(n_methods * (n_methods + 1) / (6.0 * n_blocks)))


def friedman_test(method_scores, higher_is_better=True, alpha=0.05):
    """Run the non-parametric Friedman test across k >= 3 matched methods.

    Parameters
    ----------
    method_scores : Mapping[str, Sequence[float]]
        Mapping from method name to aligned score sequence across N blocks
        (e.g., datasets or (dataset, seed) runs).
    """

    if not isinstance(method_scores, Mapping) or len(method_scores) < 3:
        raise ValueError("Friedman test requires a mapping of at least 3 methods.")

    methods = list(method_scores.keys())
    matrix = np.column_stack([
        _to_finite_array(method_scores[m], name=f"method_scores[{m!r}]")
        for m in methods
    ])
    n_blocks, n_methods = matrix.shape
    if n_blocks < 2:
        raise ValueError("Friedman test requires at least 2 blocks/runs.")

    # Rank each block (row): rank 1 = best method.
    rank_input = -matrix if higher_is_better else matrix
    ranks = np.vstack([stats.rankdata(row, method="average") for row in rank_input])
    avg_ranks = {
        method: float(np.mean(ranks[:, j]))
        for j, method in enumerate(methods)
    }

    stat, p_val = stats.friedmanchisquare(*[matrix[:, j] for j in range(n_methods)])
    cd = nemenyi_critical_difference(n_methods, n_blocks, alpha=alpha)

    return {
        "n_methods": n_methods,
        "n_blocks": n_blocks,
        "statistic": float(stat) if math.isfinite(stat) else None,
        "pvalue": float(p_val) if math.isfinite(p_val) else None,
        "significant": bool(math.isfinite(p_val) and p_val < alpha),
        "average_ranks": avg_ranks,
        "critical_difference": cd,
        "alpha": float(alpha),
    }


def build_summary_table(
    results_df,
    group_cols=("dataset", "method"),
    metric_cols=("macro_f1", "balanced_accuracy", "g_mean", "auc_pr"),
):
    """Aggregate per-run results into descriptive summary rows."""

    if not isinstance(results_df, pd.DataFrame):
        results_df = pd.DataFrame(results_df)

    if results_df.empty:
        raise ValueError("results_df cannot be empty.")

    group_cols = list(group_cols)
    for col in group_cols:
        if col not in results_df.columns:
            raise ValueError(f"Missing grouping column: {col}")

    available_metrics = [c for c in metric_cols if c in results_df.columns]
    if not available_metrics:
        raise ValueError("None of the requested metric_cols were found.")

    rows = []
    for keys, group in results_df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        row["n_runs"] = int(len(group))

        for metric in available_metrics:
            vals = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            if len(vals) == 0:
                continue
            summary = summarize_metric(vals)
            row[f"{metric}_mean"] = summary["mean"]
            row[f"{metric}_std"] = summary["std"]
            row[f"{metric}_median"] = summary["median"]
            row[f"{metric}_iqr"] = summary["iqr"]
            row[f"{metric}_ci_low"] = summary["ci_low"]
            row[f"{metric}_ci_high"] = summary["ci_high"]

        rows.append(row)

    return pd.DataFrame(rows)


def build_pairwise_significance_table(
    results_df,
    reference_method,
    candidate_methods=None,
    method_col="method",
    metric="macro_f1",
    group_col="dataset",
    pair_col="seed",
    higher_is_better=True,
    correction="holm",
    alpha=0.05,
):
    """Build a paired significance table comparing candidates against a reference."""

    if not isinstance(results_df, pd.DataFrame):
        results_df = pd.DataFrame(results_df)

    required = {method_col, metric, pair_col}
    if group_col is not None:
        required.add(group_col)
    missing = [c for c in required if c not in results_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if candidate_methods is None:
        candidate_methods = [
            m for m in results_df[method_col].unique().tolist()
            if m != reference_method
        ]

    groups = (
        results_df[group_col].unique().tolist()
        if group_col is not None
        else [None]
    )

    rows = []
    for grp in groups:
        sub = results_df if grp is None else results_df[results_df[group_col] == grp]
        ref_rows = sub[sub[method_col] == reference_method].set_index(pair_col)

        for cand in candidate_methods:
            cand_rows = sub[sub[method_col] == cand].set_index(pair_col)
            common_pairs = sorted(set(ref_rows.index).intersection(cand_rows.index))
            if not common_pairs:
                continue

            cand_vals = pd.to_numeric(
                cand_rows.loc[common_pairs, metric], errors="coerce"
            ).to_numpy()
            ref_vals = pd.to_numeric(
                ref_rows.loc[common_pairs, metric], errors="coerce"
            ).to_numpy()

            valid_mask = np.isfinite(cand_vals) & np.isfinite(ref_vals)
            if not np.any(valid_mask):
                continue

            comp = paired_comparison(
                cand_vals[valid_mask],
                ref_vals[valid_mask],
                higher_is_better=higher_is_better,
                alpha=alpha,
            )
            row = {
                "group": grp if grp is not None else "all",
                "candidate": cand,
                "reference": reference_method,
                "metric": metric,
                **comp,
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Adjust p-values within each group (or globally if one group).
    df["wilcoxon_p_adj"] = None
    df["ttest_p_adj"] = None
    for grp_val, idx in df.groupby("group").groups.items():
        indices = list(idx)
        df.loc[indices, "wilcoxon_p_adj"] = adjust_pvalues(
            df.loc[indices, "wilcoxon_p"].tolist(), method=correction
        )
        df.loc[indices, "ttest_p_adj"] = adjust_pvalues(
            df.loc[indices, "ttest_p"].tolist(), method=correction
        )

    df["significant_adj"] = df["wilcoxon_p_adj"].apply(
        lambda p: bool(p is not None and p < alpha)
    )
    return df
