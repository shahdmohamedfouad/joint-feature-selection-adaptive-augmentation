"""Phase 3 experiments for PPO, MAPPO and the single-agent ablation (Member 3).

    python -m scripts.train_phase3 --light --episodes 6 --datasets wdbc --seeds 42
    python -m scripts.train_phase3 --episodes 300              # everything

Algorithms: ppo (two independent agents), mappo, single (one joint agent),
fs_only, aug_only, random.

Finished runs are skipped, so the same command resumes after an interruption.
Per run under --out: episodes_<run>.csv, curve_<run>.png, logs/<run>.jsonl,
checkpoints/<run>/, runs/<run>.json. All runs are merged in final_results.csv.
"""

import argparse
import json
import os
import time

import numpy as np

from scripts.train_ppo import (greedy_evaluation, plot_curves, to_jsonable,
                               window_mean, write_csv)
from src.agents import AgentTeam, RandomMaskedLearner
from src.algorithms.ablation_teams import JointActionTeam, OneSideTeam
from src.algorithms.mappo import MAPPOConfig, MAPPOTeam
from src.algorithms.ppo import PPOConfig, PPOLearner
from src.environment.joint_environment import FeatureAugmentationEnv
from src.utils.data_loader import load_dataset

ALGORITHMS = ("ppo", "mappo", "single", "fs_only", "aug_only", "random")
DATASETS = ("wdbc", "diabetes", "dry_bean", "creditcard")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--algos", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--light", action="store_true")
    p.add_argument("--max-train-rows", type=int, default=10000,
                   help="stratified cap on TRAIN rows (0 = no cap); "
                        "rare classes are kept whole")
    p.add_argument("--config", default=None,
                   help="best_params.json written by scripts.tune_phase3")
    p.add_argument("--force", action="store_true", help="rerun finished runs")
    p.add_argument("--out", default=os.path.join("results", "phase3_ppo_mappo"))
    return p.parse_args(argv)


def cap_training_rows(X, y, max_rows, seed, min_per_class=500):
    """Subsample the TRAIN split only. Classes with <= min_per_class rows are
    kept whole; larger classes are reduced proportionally."""
    if not max_rows or len(y) <= max_rows:
        return X, y
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    small = counts <= min_per_class
    room = max(max_rows - counts[small].sum(), 0)
    keep = []
    for c, n, is_small in zip(classes, counts, small):
        idx = np.flatnonzero(y == c)
        if not is_small:
            size = max(min_per_class, int(room * n / counts[~small].sum()))
            idx = rng.choice(idx, min(size, n), replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    return X[keep], y[keep]


def make_team(algo, env, seed, params, feature_names):
    """``params`` are tuned hyper-parameters (may be empty)."""
    if algo == "mappo":
        return MAPPOTeam.create(env, MAPPOConfig(seed=seed, **params), feature_names)
    if algo == "random":
        return AgentTeam.from_env(env, RandomMaskedLearner(seed),
                                  RandomMaskedLearner(seed + 1000), feature_names)

    def cfg(s):
        return PPOConfig(seed=s, **params)

    if algo == "ppo":
        return AgentTeam.from_env(
            env,
            PPOLearner(env.feature_state_dim, env.n_feature_actions,
                       cfg(seed), "feature_agent"),
            PPOLearner(env.augmentation_state_dim, env.n_augmentation_actions,
                       cfg(seed + 1000), "augmentation_agent"),
            feature_names)
    if algo == "single":
        return JointActionTeam.create(env, cfg(seed), feature_names)
    active = "feature_agent" if algo == "fs_only" else "augmentation_agent"
    return OneSideTeam.create(env, active, cfg(seed), feature_names)


def load_params(path, algo, dataset):
    """Ablation arms reuse the PPO settings so the comparison stays fair."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as handle:
        best = json.load(handle)
    family = "mappo" if algo == "mappo" else "ppo"
    return best.get(family, {}).get(dataset, {})


def train(env, team, episodes, seed, log=None, meta=None):
    rows = []
    for episode in range(episodes):
        start = time.perf_counter()
        states, info = env.reset(seed=seed if episode == 0 else None)
        initial_f1, total, steps, done = info["macro_f1"], 0.0, 0, False
        while not done:
            masks = info["action_masks"]
            actions = team.select_actions(states, masks)
            before = info["feature_mask"]
            next_states, reward, terminated, truncated, info = env.step(actions)
            team.observe(states, masks, actions, reward, next_states,
                         info["action_masks"], terminated, truncated)
            if log is not None:
                log.write(json.dumps(to_jsonable({
                    **(meta or {}), "episode": episode, "step": steps,
                    "actions": actions,
                    "decision": team.describe_actions(
                        actions, feature_mask_before=before,
                        effective_amount=info["effective_amount"]),
                    "reward": reward,
                    "info": {k: v for k, v in info.items() if k != "action_masks"},
                })) + "\n")
            total += float(reward)
            steps += 1
            states, done = next_states, terminated or truncated
        team.end_episode()
        rows.append({
            "episode": episode, "cumulative_reward": total, "length": steps,
            "initial_f1": initial_f1, "final_f1": info["macro_f1"],
            "best_f1": info["best_f1"],
            "selected_features": info["selected_features"],
            "synthetic_samples": info["synthetic_count"],
            "elapsed_s": time.perf_counter() - start,
            "termination_reason": info["termination_reason"],
        })
        if episode == 0 or (episode + 1) % 10 == 0:
            recent = rows[-10:]
            print(f"  ep {episode + 1}/{episodes} "
                  f"return={np.mean([r['cumulative_reward'] for r in recent]):+.4f} "
                  f"best_f1={np.mean([r['best_f1'] for r in recent]):.4f}", flush=True)
    return rows


def make_env(data, light):
    return FeatureAugmentationEnv(data["X_train"], data["y_train"],
                                  data["X_val"], data["y_val"], light_mode=light)


def load_capped(dataset, seed, max_rows):
    data = dict(load_dataset(dataset, seed=seed))
    data["X_train"], data["y_train"] = cap_training_rows(
        data["X_train"], data["y_train"], max_rows, seed)
    return data


def run_one(args, algo, dataset, seed):
    run_id = f"{algo}_{dataset}_seed{seed}"
    result_path = os.path.join(args.out, "runs", f"{run_id}.json")
    if os.path.exists(result_path) and not args.force:
        print(f"[skip] {run_id}")
        return
    print(f"[run ] {run_id}", flush=True)

    params = load_params(args.config, algo, dataset)
    data = load_capped(dataset, seed, args.max_train_rows)
    env = make_env(data, args.light)
    team = make_team(algo, env, seed, params, data["feature_names"])

    for sub in ("logs", "runs"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    meta = {"run_id": run_id, "dataset": dataset, "algorithm": algo,
            "seed": seed, "mode": "light" if args.light else "full"}
    start = time.perf_counter()
    with open(os.path.join(args.out, "logs", f"{run_id}.jsonl"), "w",
              encoding="utf-8") as log:
        rows = train(env, team, args.episodes, seed, log, meta)
    train_time = time.perf_counter() - start

    team.save(os.path.join(args.out, "checkpoints", run_id))
    write_csv(os.path.join(args.out, f"episodes_{run_id}.csv"), rows)
    plot_curves(rows, os.path.join(args.out, f"curve_{run_id}.png"), run_id)

    result = greedy_evaluation(env, team, data, seed)
    result.update(
        meta, episodes=args.episodes, train_rows=len(data["y_train"]),
        train_time_s=train_time, params=json.dumps(params),
        avg_return_first10pct=window_mean(rows, "cumulative_reward", True),
        avg_return_last10pct=window_mean(rows, "cumulative_reward", False),
        avg_episode_length=float(np.mean([r["length"] for r in rows])))

    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(to_jsonable(result), handle, indent=2)


def merge_results(out):
    folder = os.path.join(out, "runs")
    rows = []
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            rows.append(json.load(handle))
    write_csv(os.path.join(out, "final_results.csv"), rows)
    return rows


def main(argv=None):
    args = parse_args(argv)
    for dataset in args.datasets:
        for seed in args.seeds:
            for algo in args.algos:
                run_one(args, algo, dataset, seed)
                merge_results(args.out)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
