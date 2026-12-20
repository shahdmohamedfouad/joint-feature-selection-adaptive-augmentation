"""Evaluate trained DQN checkpoints on validation and held-out test splits.

Loads trained ``feature_agent`` and ``augmentation_agent`` checkpoints from
``--in`` (default ``results/dqn``), runs greedy rollouts (``explore=False``),
selects the best-validation configuration per run, evaluates it once on the
held-out test set alongside the no-augmentation Random Forest baseline, and
writes outputs to ``<in>/evaluation/``.

Usage (from the project root):
    python -m scripts.evaluate_dqn
    python -m scripts.evaluate_dqn --in results/dqn --random-dir results/dqn_random --vanilla-dir results/dqn_vanilla
"""

import argparse
import csv
import json
import os
import re

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.agents import AgentTeam
from src.algorithms.dqn import DQNLearner
from src.environment.joint_environment import FeatureAugmentationEnv
from src.evaluation.evaluator import evaluate_model
from src.utils.data_loader import load_dataset


METRICS = ("macro_f1", "balanced_accuracy", "g_mean", "auc_pr")


def parse_args():

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--in", dest="in_dir", default=os.path.join("results", "dqn"))
    p.add_argument("--random-dir", default=os.path.join("results", "dqn_random"))
    p.add_argument("--vanilla-dir", default=os.path.join("results", "dqn_vanilla"))
    p.add_argument("--light", action="store_true", help="match light-mode training")
    p.add_argument("--no-xai", action="store_true", help="match no-xai training")
    return p.parse_args()


def read_csv_rows(path):

    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _wilcoxon_p(diffs):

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


def evaluate_checkpoint_run(ckpt_dir, run_id, dataset, seed, light=False, use_xai=True):

    data = load_dataset(dataset, seed=seed)
    env = FeatureAugmentationEnv(
        data["X_train"], data["y_train"], data["X_val"], data["y_val"],
        light_mode=light, use_xai=use_xai,
    )

    fl = DQNLearner.load(os.path.join(ckpt_dir, "feature_agent"), "feature_agent")
    al = DQNLearner.load(os.path.join(ckpt_dir, "augmentation_agent"), "augmentation_agent")
    team = AgentTeam.from_env(env, fl, al, feature_names=data["feature_names"])

    states, info = env.reset(seed=seed)
    best = {
        "val_f1": float(info["macro_f1"]),
        "mask": env.feature_mask.copy(),
        "X": env.X_train.copy(),
        "y": env.y_train.copy(),
        "added": int(info["synthetic_count"]),
        "best_step": 0,
    }

    trajectory = [{
        "step": 0,
        "val_macro_f1": float(info["macro_f1"]),
        "selected_features": int(info["selected_features"]),
        "synthetic_samples": int(info["synthetic_count"]),
        "feature_action": None,
        "augmentation_action": None,
        "reward": 0.0,
    }]

    done = False
    step_idx = 0
    total_reward = 0.0

    while not done:
        masks = info["action_masks"]
        prev_mask = info["feature_mask"]
        actions = team.select_actions(states, masks, explore=False)
        next_states, reward, terminated, truncated, next_info = env.step(actions)
        step_idx += 1
        total_reward += float(reward)

        desc = team.describe_actions(
            actions,
            feature_mask_before=prev_mask,
            effective_amount=next_info["effective_amount"],
        )
        trajectory.append({
            "step": step_idx,
            "val_macro_f1": float(next_info["macro_f1"]),
            "selected_features": int(next_info["selected_features"]),
            "synthetic_samples": int(next_info["synthetic_count"]),
            "feature_action": desc["feature_agent"]["text"],
            "augmentation_action": desc["augmentation_agent"]["text"],
            "reward": float(reward),
        })

        if next_info["macro_f1"] > best["val_f1"]:
            best = {
                "val_f1": float(next_info["macro_f1"]),
                "mask": env.feature_mask.copy(),
                "X": env.X_train.copy(),
                "y": env.y_train.copy(),
                "added": int(next_info["synthetic_count"]),
                "best_step": step_idx,
            }

        states, info = next_states, next_info
        done = terminated or truncated

    def fit_and_test(X, y, mask):
        model = RandomForestClassifier(
            n_estimators=env.n_estimators, random_state=seed, n_jobs=1
        ).fit(X[:, mask], y)
        return evaluate_model(model, data["X_test"][:, mask], data["y_test"])

    agent_test = fit_and_test(best["X"], best["y"], best["mask"])
    all_features = np.ones(env.n_features, dtype=bool)
    base_test = fit_and_test(data["X_train"], data["y_train"], all_features)

    row = {
        "run_id": run_id,
        "dataset": dataset,
        "seed": seed,
        "val_macro_f1": best["val_f1"],
        "best_step": best["best_step"],
        "greedy_steps": step_idx,
        "greedy_return": total_reward,
        "selected_features": int(best["mask"].sum()),
        "total_features": int(env.n_features),
        "synthetic_samples": best["added"],
    }
    for key in METRICS:
        row[f"test_{key}"] = float(agent_test[key])
        row[f"baseline_test_{key}"] = float(base_test[key])

    return row, trajectory


def aggregate_metrics(rows):

    by_dataset = {}
    for r in rows:
        by_dataset.setdefault(r["dataset"], []).append(r)

    summary = {}
    for ds, ds_rows in sorted(by_dataset.items()):
        ds_summary = {"n": len(ds_rows), "metrics": {}}
        for col in (
            [f"test_{m}" for m in METRICS]
            + [f"baseline_test_{m}" for m in METRICS]
            + ["val_macro_f1", "selected_features", "synthetic_samples", "greedy_return"]
        ):
            vals = [float(r[col]) for r in ds_rows if r.get(col) is not None]
            if vals:
                ds_summary["metrics"][col] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                }
        summary[ds] = ds_summary
    return summary


def main():

    args = parse_args()
    ckpt_root = os.path.join(args.in_dir, "checkpoints")
    if not os.path.isdir(ckpt_root):
        raise SystemExit(f"No checkpoints folder found at {ckpt_root}")

    eval_dir = os.path.join(args.in_dir, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    run_rows = []
    for run_id in sorted(os.listdir(ckpt_root)):
        ckpt_dir = os.path.join(ckpt_root, run_id)
        if not os.path.isdir(ckpt_dir):
            continue
        m = re.match(r"^dqn_(.+)_seed(\d+)$", run_id)
        if not m:
            continue
        if not os.path.exists(os.path.join(ckpt_dir, "feature_agent.pt")):
            continue

        dataset, seed = m.group(1), int(m.group(2))
        row, trajectory = evaluate_checkpoint_run(
            ckpt_dir, run_id, dataset, seed,
            light=args.light, use_xai=not args.no_xai,
        )
        run_rows.append(row)

        with open(os.path.join(eval_dir, f"trajectory_{run_id}.json"), "w", encoding="utf-8") as fh:
            json.dump({"run_id": run_id, "trajectory": trajectory}, fh, indent=2)

        print(
            f"[eval] {run_id}: val_f1={row['val_macro_f1']:.4f}  "
            f"test_f1={row['test_macro_f1']:.4f}  "
            f"baseline_f1={row['baseline_test_macro_f1']:.4f}  "
            f"features={row['selected_features']}/{row['total_features']}  "
            f"syn={row['synthetic_samples']}"
        )

    if not run_rows:
        raise SystemExit("No completed DQN checkpoints found to evaluate.")

    run_rows.sort(key=lambda r: (r["dataset"], r["seed"]))

    csv_path = os.path.join(eval_dir, "evaluation_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)

    rnd_rows = read_csv_rows(os.path.join(args.random_dir, "final_results.csv"))
    van_rows = read_csv_rows(os.path.join(args.vanilla_dir, "final_results.csv"))
    rnd_by = {(r["dataset"], int(r["seed"])): r for r in rnd_rows}
    van_by = {(r["dataset"], int(r["seed"])): r for r in van_rows}

    summary = aggregate_metrics(run_rows)
    comparisons = {}
    report_lines = []

    for ds in sorted({r["dataset"] for r in run_rows}):
        ds_rows = [r for r in run_rows if r["dataset"] == ds]
        report_lines.append("=" * 60)
        report_lines.append(f"{ds}  (n={len(ds_rows)} seeds)")
        report_lines.append("=" * 60)

        for m_name in METRICS:
            d_stats = summary[ds]["metrics"][f"test_{m_name}"]
            b_stats = summary[ds]["metrics"][f"baseline_test_{m_name}"]
            rnd_vals = [
                float(rnd_by[(ds, r["seed"])][f"test_{m_name}"])
                for r in ds_rows if (ds, r["seed"]) in rnd_by
            ]
            r_str = (
                f" | Random: {np.mean(rnd_vals):.4f} +/- "
                f"{(np.std(rnd_vals, ddof=1) if len(rnd_vals) > 1 else 0.0):.4f}"
                if rnd_vals else ""
            )
            report_lines.append(
                f"  {m_name:<18} DQN: {d_stats['mean']:.4f} +/- {d_stats['std']:.4f} | "
                f"Baseline: {b_stats['mean']:.4f} +/- {b_stats['std']:.4f}{r_str}"
            )

        diffs_base = [r["test_macro_f1"] - r["baseline_test_macro_f1"] for r in ds_rows]
        diffs_rnd = [
            r["test_macro_f1"] - float(rnd_by[(ds, r["seed"])]["test_macro_f1"])
            for r in ds_rows if (ds, r["seed"]) in rnd_by
        ]

        comparisons[ds] = {
            "dqn_vs_baseline_f1_diff": float(np.mean(diffs_base)),
            "dqn_vs_baseline_wins_ties_losses": [
                sum(d > 1e-12 for d in diffs_base),
                sum(abs(d) <= 1e-12 for d in diffs_base),
                sum(d < -1e-12 for d in diffs_base),
            ],
            "dqn_vs_baseline_wilcoxon_p": _wilcoxon_p(diffs_base),
        }
        if diffs_rnd:
            comparisons[ds].update({
                "dqn_vs_random_f1_diff": float(np.mean(diffs_rnd)),
                "dqn_vs_random_wins_ties_losses": [
                    sum(d > 1e-12 for d in diffs_rnd),
                    sum(abs(d) <= 1e-12 for d in diffs_rnd),
                    sum(d < -1e-12 for d in diffs_rnd),
                ],
                "dqn_vs_random_wilcoxon_p": _wilcoxon_p(diffs_rnd),
            })

        if any((ds, r["seed"]) in van_by for r in ds_rows):
            van_pairs = [
                (r["seed"], r["test_macro_f1"], float(van_by[(ds, r["seed"])]["test_macro_f1"]))
                for r in ds_rows if (ds, r["seed"]) in van_by
            ]
            comparisons[ds]["double_vs_vanilla_seed42"] = [
                {"seed": s, "double_dqn": d, "vanilla_dqn": v, "diff": d - v}
                for s, d, v in van_pairs
            ]
        report_lines.append("")

    with open(os.path.join(eval_dir, "evaluation_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "comparisons": comparisons}, fh, indent=2)

    with open(os.path.join(eval_dir, "evaluation_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report_lines) + "\n")

    print(f"\nSaved evaluation outputs to {eval_dir}")


if __name__ == "__main__":
    main()
