"""Summarize DQN training logs, diagnostics, ablations, and report figures.

Reads ``results/dqn/`` (plus optional ``results/dqn_random/`` and
``results/dqn_vanilla/``), writes ``results/dqn/summary.md``, generates
combined diagnostic figures under ``results/dqn/``, and writes 3 report
figures under ``docs/reports/figures/``.

Usage (from the project root):
    python -m scripts.summarize_dqn
    python -m scripts.summarize_dqn --in results/dqn --random-dir results/dqn_random --vanilla-dir results/dqn_vanilla
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--in", dest="in_dir", default=os.path.join("results", "dqn"))
    p.add_argument("--random-dir", default=os.path.join("results", "dqn_random"))
    p.add_argument("--vanilla-dir", default=os.path.join("results", "dqn_vanilla"))
    p.add_argument("--figures-dir", default=os.path.join("docs", "reports", "figures"))
    return p.parse_args()


def read_csv(path):

    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def read_json(path):

    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def smooth(values, window=20):

    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def mean_std(vals):

    if not vals:
        return 0.0, 0.0
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, s


def wilcoxon_p(diffs):

    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    nz = [d for d in diffs if abs(d) > 1e-12]
    if len(nz) < 2:
        return None
    try:
        return float(wilcoxon(nz).pvalue)
    except Exception:
        return None


def load_episodes_by_dataset(folder, prefix):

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
        rows = read_csv(os.path.join(folder, fname))
        if rows:
            out.setdefault(ds, {})[int(seed_s)] = rows
    return out


def analyze_action_logs(folder, prefix):
    """Count augmentation methods and feature toggles from logs/*.jsonl."""

    log_dir = os.path.join(folder, "logs")
    stats = {}
    if not os.path.isdir(log_dir):
        return stats

    for fname in sorted(os.listdir(log_dir)):
        if not (fname.startswith(f"{prefix}_") and fname.endswith(".jsonl")):
            continue
        stem = fname[len(f"{prefix}_"):-6]
        if "_seed" not in stem:
            continue
        ds, _ = stem.rsplit("_seed", 1)
        ds_stat = stats.setdefault(ds, {
            "steps": 0, "drops": 0, "restores": 0, "fs_noop": 0,
            "aug_methods": {"SMOTE": 0, "ADASYN": 0, "ROS": 0, "Gaussian": 0, "noop": 0},
        })
        with open(os.path.join(log_dir, fname), encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                ds_stat["steps"] += 1
                fa = rec["decision"]["feature_agent"]["kind"]
                if fa == "drop":
                    ds_stat["drops"] += 1
                elif fa == "restore":
                    ds_stat["restores"] += 1
                else:
                    ds_stat["fs_noop"] += 1
                aa = rec["decision"]["augmentation_agent"]
                method = aa.get("method") or "noop"
                ds_stat["aug_methods"][method] = ds_stat["aug_methods"].get(method, 0) + 1
    return stats


def make_learning_curve_figure(dqn_eps, rnd_eps, out_path):

    datasets = sorted(dqn_eps)
    if not datasets:
        return
    fig, axes = plt.subplots(len(datasets), 2, figsize=(12, 4 * len(datasets)), squeeze=False)

    for row_idx, ds in enumerate(datasets):
        for col_idx, (metric, title) in enumerate((
            ("cumulative_reward", "Cumulative shared reward"),
            ("best_f1", "Best validation Macro-F1"),
        )):
            ax = axes[row_idx, col_idx]
            dqn_curves = [
                [float(r[metric]) for r in rows]
                for _, rows in sorted(dqn_eps[ds].items())
            ]
            min_len = min(len(c) for c in dqn_curves)
            arr = np.asarray([c[:min_len] for c in dqn_curves], dtype=float)
            sm = np.asarray([smooth(c) for c in arr])
            x = np.arange(sm.shape[1]) + (min_len - sm.shape[1])
            mean_c = sm.mean(axis=0)
            std_c = sm.std(axis=0)
            ax.plot(x, mean_c, label="Double DQN (mean)", color="#1f77b4", linewidth=2)
            ax.fill_between(x, mean_c - std_c, mean_c + std_c, color="#1f77b4", alpha=0.2)

            if ds in rnd_eps and rnd_eps[ds]:
                rnd_curves = [
                    [float(r[metric]) for r in rows]
                    for _, rows in sorted(rnd_eps[ds].items())
                ]
                r_min = min(len(c) for c in rnd_curves)
                r_arr = np.asarray([c[:r_min] for c in rnd_curves], dtype=float)
                r_sm = np.asarray([smooth(c) for c in r_arr])
                rx = np.arange(r_sm.shape[1]) + (r_min - r_sm.shape[1])
                r_mean = r_sm.mean(axis=0)
                r_std = r_sm.std(axis=0)
                ax.plot(rx, r_mean, label="Random masked (mean)", color="#7f7f7f", linestyle="--")
                ax.fill_between(rx, r_mean - r_std, r_mean + r_std, color="#7f7f7f", alpha=0.15)

            ax.set_title(f"{ds.upper()} — {title}")
            ax.set_xlabel("Episode")
            ax.legend()
            ax.grid(alpha=0.25)

    fig.suptitle("DQN Training Learning Curves (20-episode moving average across seeds)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_diagnostics_and_ablation_figure(dqn_dir, vanilla_dir, dqn_eps, van_eps, out_path):

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # Panel 1 & 2: Huber Loss and Mean Q over updates for Double DQN (seed 42)
    for ds, color in (("wdbc", "#1f77b4"), ("diabetes", "#ff7f0e")):
        ulog = read_json(os.path.join(dqn_dir, f"update_log_dqn_{ds}_seed42.json"))
        if not ulog:
            continue
        fa = ulog.get("feature_agent", [])
        if fa:
            steps = [u["update"] for u in fa]
            losses = smooth([u["loss"] for u in fa], window=25)
            qvals = smooth([u["mean_q"] for u in fa], window=25)
            axes[0].plot(steps[len(steps) - len(losses):], losses, label=f"{ds} (feature)", color=color)
            axes[1].plot(steps[len(steps) - len(qvals):], qvals, label=f"{ds} Double DQN", color=color)

        vlog = read_json(os.path.join(vanilla_dir, f"update_log_dqn_{ds}_seed42.json"))
        if vlog and vlog.get("feature_agent"):
            vfa = vlog["feature_agent"]
            vsteps = [u["update"] for u in vfa]
            vqvals = smooth([u["mean_q"] for u in vfa], window=25)
            axes[1].plot(vsteps[len(vsteps) - len(vqvals):], vqvals,
                         label=f"{ds} Vanilla DQN", color=color, linestyle="--", alpha=0.8)

    axes[0].set_title("Feature Agent Huber Loss (seed 42)")
    axes[0].set_xlabel("Gradient updates")
    axes[0].set_ylabel("Smooth L1 loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Q-Value Estimates: Double vs. Vanilla")
    axes[1].set_xlabel("Gradient updates")
    axes[1].set_ylabel("Mean predicted Q")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel 3: Ablation — Episode Return (seed 42) Double vs Vanilla DQN
    for ds, color in (("wdbc", "#1f77b4"), ("diabetes", "#ff7f0e")):
        if ds in dqn_eps and 42 in dqn_eps[ds]:
            ret = smooth([float(r["cumulative_reward"]) for r in dqn_eps[ds][42]], window=20)
            axes[2].plot(np.arange(len(ret)) + (len(dqn_eps[ds][42]) - len(ret)), ret,
                         label=f"{ds} Double DQN", color=color)
        if ds in van_eps and 42 in van_eps[ds]:
            vret = smooth([float(r["cumulative_reward"]) for r in van_eps[ds][42]], window=20)
            axes[2].plot(np.arange(len(vret)) + (len(van_eps[ds][42]) - len(vret)), vret,
                         label=f"{ds} Vanilla DQN", color=color, linestyle="--", alpha=0.8)

    axes[2].set_title("Ablation: Episode Return (seed 42)")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Cumulative shared reward")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.suptitle("DQN Training Diagnostics & Double vs. Vanilla DQN Ablation")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_test_comparison_figure(dqn_final, rnd_final, out_path):

    datasets = sorted({r["dataset"] for r in dqn_final})
    if not datasets:
        return
    rnd_by = {(r["dataset"], int(r["seed"])): r for r in rnd_final}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    x = np.arange(len(datasets))
    width = 0.25

    for idx, (metric, label) in enumerate((
        ("test_macro_f1", "Test Macro-F1"),
        ("test_balanced_accuracy", "Test Balanced Accuracy"),
    )):
        ax = axes[idx]
        dqn_m, dqn_s, base_m, base_s, rnd_m, rnd_s = [], [], [], [], [], []
        base_col = f"baseline_{metric}"
        for ds in datasets:
            rows = [r for r in dqn_final if r["dataset"] == ds]
            dm, ds_std = mean_std([float(r[metric]) for r in rows])
            bm, bs_std = mean_std([float(r[base_col]) for r in rows])
            dqn_m.append(dm)
            dqn_s.append(ds_std)
            base_m.append(bm)
            base_s.append(bs_std)
            rvals = [float(rnd_by[(ds, int(r["seed"]))][metric]) for r in rows if (ds, int(r["seed"])) in rnd_by]
            rm, rs_std = mean_std(rvals)
            rnd_m.append(rm)
            rnd_s.append(rs_std)

        ax.bar(x - width, dqn_m, width, yerr=dqn_s, capsize=4, label="DQN", color="#1f77b4")
        ax.bar(x, base_m, width, yerr=base_s, capsize=4, label="Baseline (No Aug)", color="#2ca02c")
        if any(rnd_m):
            ax.bar(x + width, rnd_m, width, yerr=rnd_s, capsize=4, label="Random Masked", color="#7f7f7f")

        ax.set_xticks(x, [d.upper() for d in datasets])
        ax.set_ylabel(label)
        ax.set_title(f"{label} (mean ± std)")
        ax.set_ylim(0.55, 1.03)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Held-out Test Performance: DQN vs. Baseline vs. Random Policy")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():

    args = parse_args()
    os.makedirs(args.figures_dir, exist_ok=True)

    dqn_final = read_csv(os.path.join(args.in_dir, "final_results.csv"))
    rnd_final = read_csv(os.path.join(args.random_dir, "final_results.csv"))
    van_final = read_csv(os.path.join(args.vanilla_dir, "final_results.csv"))

    dqn_eps = load_episodes_by_dataset(args.in_dir, "dqn")
    rnd_eps = load_episodes_by_dataset(args.random_dir, "random")
    van_eps = load_episodes_by_dataset(args.vanilla_dir, "dqn")

    action_stats = analyze_action_logs(args.in_dir, "dqn")

    # 3 figures in docs/reports/figures/ (and copies in results/dqn/)
    fig1_rep = os.path.join(args.figures_dir, "curve_dqn_learning.png")
    fig2_rep = os.path.join(args.figures_dir, "dqn_diagnostics_and_ablation.png")
    fig3_rep = os.path.join(args.figures_dir, "dqn_test_comparison.png")

    make_learning_curve_figure(dqn_eps, rnd_eps, fig1_rep)
    make_diagnostics_and_ablation_figure(args.in_dir, args.vanilla_dir, dqn_eps, van_eps, fig2_rep)
    make_test_comparison_figure(dqn_final, rnd_final, fig3_rep)

    make_learning_curve_figure(dqn_eps, rnd_eps, os.path.join(args.in_dir, "summary_learning_curves.png"))
    make_diagnostics_and_ablation_figure(
        args.in_dir, args.vanilla_dir, dqn_eps, van_eps,
        os.path.join(args.in_dir, "summary_diagnostics_ablation.png"),
    )
    make_test_comparison_figure(dqn_final, rnd_final, os.path.join(args.in_dir, "summary_test_comparison.png"))

    rnd_by = {(r["dataset"], int(r["seed"])): r for r in rnd_final}
    van_by = {(r["dataset"], int(r["seed"])): r for r in van_final}

    lines = [
        "# DQN Experiment Summary",
        "",
        f"Source directory: `{args.in_dir}`",
        "",
        "## 1. Held-out Test Performance (mean ± std across seeds)",
        "",
        "| Dataset | Metric | DQN | Baseline (No Aug) | Random Masked |",
        "|---|---|---|---|---|",
    ]

    for ds in sorted({r["dataset"] for r in dqn_final}):
        rows = [r for r in dqn_final if r["dataset"] == ds]
        for key, label in (
            ("macro_f1", "Macro-F1"),
            ("balanced_accuracy", "Balanced accuracy"),
            ("g_mean", "G-mean"),
            ("auc_pr", "AUC-PR"),
        ):
            dm, ds_std = mean_std([float(r[f"test_{key}"]) for r in rows])
            bm, bs_std = mean_std([float(r[f"baseline_test_{key}"]) for r in rows])
            rvals = [float(rnd_by[(ds, int(r["seed"]))][f"test_{key}"])
                     for r in rows if (ds, int(r["seed"])) in rnd_by]
            rm, rs_std = mean_std(rvals)
            r_cell = f"{rm:.4f} ± {rs_std:.4f}" if rvals else "—"
            lines.append(
                f"| {ds.upper()} | {label} | {dm:.4f} ± {ds_std:.4f} | "
                f"{bm:.4f} ± {bs_std:.4f} | {r_cell} |"
            )

    lines += [
        "",
        "## 2. Learning Evidence During Training (First 10% vs Last 10% Episodes)",
        "",
        "| Dataset | Policy | First 10% Return | Last 10% Return | Improvement |",
        "|---|---|---|---|---|",
    ]
    for ds in sorted({r["dataset"] for r in dqn_final}):
        rows = [r for r in dqn_final if r["dataset"] == ds]
        f10 = float(np.mean([float(r["avg_return_first10pct"]) for r in rows]))
        l10 = float(np.mean([float(r["avg_return_last10pct"]) for r in rows]))
        lines.append(f"| {ds.upper()} | DQN | {f10:+.4f} | {l10:+.4f} | {l10 - f10:+.4f} |")
        rrows = [rnd_by[(ds, int(r["seed"]))] for r in rows if (ds, int(r["seed"])) in rnd_by]
        if rrows:
            rf10 = float(np.mean([float(r["avg_return_first10pct"]) for r in rrows]))
            rl10 = float(np.mean([float(r["avg_return_last10pct"]) for r in rrows]))
            lines.append(f"| {ds.upper()} | Random | {rf10:+.4f} | {rl10:+.4f} | {rl10 - rf10:+.4f} |")

    lines += [
        "",
        "## 3. Agent Behaviour & Action Breakdown",
        "",
        "| Dataset | Selected Features | Synthetic Samples | Avg Ep. Length | Train Time (s) |",
        "|---|---|---|---|---|",
    ]
    for ds in sorted({r["dataset"] for r in dqn_final}):
        rows = [r for r in dqn_final if r["dataset"] == ds]
        tot_f = int(rows[0]["total_features"])
        sf = float(np.mean([float(r["selected_features"]) for r in rows]))
        syn = float(np.mean([float(r["synthetic_samples"]) for r in rows]))
        el = float(np.mean([float(r["avg_episode_length"]) for r in rows]))
        tt = float(np.mean([float(r["train_time_s"]) for r in rows]))
        lines.append(f"| {ds.upper()} | {sf:.1f} / {tot_f} | {syn:.1f} | {el:.2f} | {tt:.1f} |")

    if action_stats:
        lines += ["", "Action distribution over training logs:", ""]
        for ds, st in sorted(action_stats.items()):
            lines.append(
                f"- **{ds.upper()}** ({st['steps']} steps): Feature drops={st['drops']}, "
                f"restores={st['restores']}, noop={st['fs_noop']}; "
                f"Augmentation={st['aug_methods']}"
            )

    if van_by:
        lines += [
            "",
            "## 4. Vanilla DQN Ablation (Seed 42)",
            "",
            "| Dataset | Variant | Val Macro-F1 | Test Macro-F1 | Selected Features | Synthetic Samples |",
            "|---|---|---|---|---|---|",
        ]
        for ds in sorted({r["dataset"] for r in van_final}):
            d_row = next((r for r in dqn_final if r["dataset"] == ds and int(r["seed"]) == 42), None)
            v_row = van_by.get((ds, 42))
            if d_row:
                lines.append(
                    f"| {ds.upper()} | Double DQN (default) | {float(d_row['val_macro_f1']):.4f} | "
                    f"{float(d_row['test_macro_f1']):.4f} | {d_row['selected_features']} / {d_row['total_features']} | "
                    f"{d_row['synthetic_samples']} |"
                )
            if v_row:
                lines.append(
                    f"| {ds.upper()} | Vanilla DQN | {float(v_row['val_macro_f1']):.4f} | "
                    f"{float(v_row['test_macro_f1']):.4f} | {v_row['selected_features']} / {v_row['total_features']} | "
                    f"{v_row['synthetic_samples']} |"
                )

    summary_path = os.path.join(args.in_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(f"Wrote {summary_path} and 3 figures to {args.figures_dir}")


if __name__ == "__main__":
    main()
