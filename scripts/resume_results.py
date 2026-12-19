"""Rebuild final_results.csv from what an interrupted sweep already saved.

train_ppo writes final_results.csv only after the very last run, so killing it
halfway throws the whole table away even though every finished run already
saved its own weights (checkpoints/<run_id>/) and per-episode history
(episodes_<run_id>.csv).

This script finds every run that finished, re-loads the PPO weights, runs the
same greedy evaluation train_ppo uses at the end of a run, and writes the same
final_results.csv -- so you restart from the last finished run instead of from
scratch. Nothing is retrained.

Random controls save no weights; their policy does not learn, so it is rebuilt
from the seed (a uniform random masker) in seconds.

Usage (from the project root):
    python -m scripts.resume_results --out results/ppo_10
"""
import argparse
import csv
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.getcwd())          # so "src" and "scripts" resolve
                                         # from the project root either way
from src.agents import AgentTeam, RandomMaskedLearner
from src.algorithms.ppo import PPOLearner
from src.environment.joint_environment import FeatureAugmentationEnv
from src.utils.data_loader import load_dataset

from scripts.train_ppo import greedy_evaluation, to_jsonable

COLUMNS = [
    "val_macro_f1", "selected_features", "total_features", "synthetic_samples",
    "test_macro_f1", "baseline_test_macro_f1",
    "test_balanced_accuracy", "baseline_test_balanced_accuracy",
    "test_g_mean", "baseline_test_g_mean",
    "test_auc_pr", "baseline_test_auc_pr",
    "run_id", "dataset", "seed", "algorithm", "episodes", "train_time_s",
    "avg_return_first10pct", "avg_return_last10pct", "avg_episode_length",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="results folder that holds checkpoints/")
    p.add_argument("--light", action="store_true", help="same flag the run used")
    p.add_argument("--no-xai", action="store_true", help="same flag the run used")
    return p.parse_args()


def window_mean(rows, first):
    n = max(1, len(rows) // 10)
    part = rows[:n] if first else rows[-n:]
    return float(np.mean([float(r["cumulative_reward"]) for r in part]))


def read_episodes(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main():
    args = parse_args()
    ckpt_root = os.path.join(args.out, "checkpoints")
    if not os.path.isdir(ckpt_root):
        raise SystemExit(f"No checkpoints folder in {args.out}")

    found = {d for d in os.listdir(ckpt_root)
             if os.path.isdir(os.path.join(ckpt_root, d))}
    for f in os.listdir(args.out):
        m = re.match(r"^episodes_(.+_seed\d+)\.csv$", f)
        if m:
            found.add(m.group(1))
    run_ids = sorted(found)

    results = []
    for run_id in run_ids:
        m = re.match(r"^(ppo|random)_(.+)_seed(\d+)$", run_id)
        if not m:
            print(f"[skip] {run_id}: unrecognised folder name")
            continue
        algorithm, dataset, seed = m.group(1), m.group(2), int(m.group(3))
        ckpt_dir = os.path.join(ckpt_root, run_id)
        if algorithm == "ppo":
            if not os.path.exists(os.path.join(ckpt_dir, "feature_agent.pt")):
                print(f"[skip] {run_id}: training did not finish (no weights)")
                continue
        elif not os.path.exists(os.path.join(args.out, f"episodes_{run_id}.csv")):
            print(f"[skip] {run_id}: training did not finish")
            continue

        data = load_dataset(dataset, seed=seed)
        env = FeatureAugmentationEnv(
            data["X_train"], data["y_train"], data["X_val"], data["y_val"],
            light_mode=args.light, use_xai=not args.no_xai,
        )

        if algorithm == "ppo":
            fl = PPOLearner.load(os.path.join(ckpt_dir, "feature_agent"), "feature_agent")
            al = PPOLearner.load(os.path.join(ckpt_dir, "augmentation_agent"), "augmentation_agent")
        else:
            fl = RandomMaskedLearner(seed)
            al = RandomMaskedLearner(seed + 1000)

        team = AgentTeam.from_env(env, fl, al, feature_names=data["feature_names"])
        result = greedy_evaluation(env, team, data, seed)

        rows = read_episodes(os.path.join(args.out, f"episodes_{run_id}.csv"))
        if rows:
            result.update(
                episodes=len(rows),
                train_time_s=sum(float(r.get("elapsed_s", 0) or 0) for r in rows),
                avg_return_first10pct=window_mean(rows, True),
                avg_return_last10pct=window_mean(rows, False),
                avg_episode_length=float(np.mean([float(r["length"]) for r in rows])),
            )
        else:
            result.update(episodes=None, train_time_s=None,
                          avg_return_first10pct=None,
                          avg_return_last10pct=None,
                          avg_episode_length=None)

        result.update(run_id=run_id, dataset=dataset, seed=seed, algorithm=algorithm)
        results.append(result)
        print(f"[ok] {run_id}  test_macro_f1={result['test_macro_f1']:.4f}  "
              f"baseline={result['baseline_test_macro_f1']:.4f}")

    if not results:
        raise SystemExit("Nothing to rebuild.")

    results.sort(key=lambda r: (r["dataset"], r["seed"]))

    path = os.path.join(args.out, "final_results.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow({k: to_jsonable(r.get(k)) for k in COLUMNS})
    print(f"\nWrote {len(results)} rows to {path}")


if __name__ == "__main__":
    main()
