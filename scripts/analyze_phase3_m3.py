"""Summarise the PPO / MAPPO runs and the single- vs two-agent ablation.

    python -m scripts.analyze_phase3_m3

Writes under <results>/analysis: summary.csv (mean and std over seeds),
paired.csv (per-seed differences against MAPPO and PPO), one bar chart per
dataset and ablation.md (tables ready for the report).
"""

import argparse
import os

import numpy as np
import pandas as pd

METRICS = ["test_macro_f1", "test_balanced_accuracy", "test_g_mean",
           "test_auc_pr", "selected_features", "synthetic_samples",
           "avg_return_last10pct", "avg_episode_length", "train_time_s"]


def summarise(frame):
    grouped = frame.groupby(["dataset", "algorithm"])
    out = grouped[METRICS].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_seeds"] = grouped["seed"].nunique()
    return out.reset_index()


def paired(frame, references=("mappo", "ppo"), metric="test_macro_f1"):
    rows = []
    for dataset, part in frame.groupby("dataset"):
        table = part.pivot(index="seed", columns="algorithm", values=metric)
        for ref in references:
            if ref not in table:
                continue
            for other in table.columns:
                if other == ref or (ref == "ppo" and other == "mappo"):
                    continue
                diff = (table[ref] - table[other]).dropna()
                if diff.empty:
                    continue
                rows.append({"dataset": dataset, "comparison": f"{ref} - {other}",
                             "mean_diff": diff.mean(), "seeds": len(diff),
                             "wins": int((diff > 1e-12).sum()),
                             "ties": int((diff.abs() <= 1e-12).sum()),
                             "losses": int((diff < -1e-12).sum())})
    return pd.DataFrame(rows)


def markdown(frame):
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(
            f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default=os.path.join("results", "phase3_ppo_mappo"))
    args = p.parse_args(argv)

    frame = pd.read_csv(os.path.join(args.results, "final_results.csv"))
    out = os.path.join(args.results, "analysis")
    os.makedirs(out, exist_ok=True)

    summary = summarise(frame)
    diffs = paired(frame)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    diffs.to_csv(os.path.join(out, "paired.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text = ["## Single-agent vs. two-agent ablation", "",
            f"Mode: {', '.join(sorted(frame['mode'].unique()))}. "
            f"Episodes: {sorted(frame['episodes'].unique().tolist())}.", ""]

    for dataset, part in summary.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(part["algorithm"], part["test_macro_f1_mean"],
               yerr=part["test_macro_f1_std"].fillna(0), capsize=4)
        ax.set_ylabel("test Macro-F1")
        ax.set_title(dataset)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"ablation_{dataset}.png"), dpi=130)
        plt.close(fig)

        table = part[["algorithm", "n_seeds"]].copy()
        for metric in METRICS[:6]:
            table[metric] = [
                f"{m:.4f} ± {0 if np.isnan(s) else s:.4f}"
                for m, s in zip(part[f"{metric}_mean"], part[f"{metric}_std"])]
        text += [f"### {dataset}", "", markdown(table), "",
                 f"![{dataset}](ablation_{dataset}.png)", ""]

    if not diffs.empty:
        text += ["### Paired differences (test Macro-F1, per seed)", "",
                 markdown(diffs), "",
                 "With 3 seeds a two-sided Wilcoxon test cannot go below p = 0.25, "
                 "so no significance is claimed."]

    with open(os.path.join(out, "ablation.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(text) + "\n")
    print(f"Saved analysis to {out}")


if __name__ == "__main__":
    main()
