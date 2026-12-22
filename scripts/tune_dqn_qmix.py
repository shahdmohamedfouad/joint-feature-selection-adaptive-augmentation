"""Validation-only hyperparameter tuning for DQN and QMIX (Phase 3).

Evaluates candidate hyperparameter configurations across ``wdbc`` and
``diabetes`` using ONLY training and validation splits (the held-out test set
is never touched during tuning). Saves all trial metrics, a comparison chart,
and the selected best configurations to ``results/tuning/``.

Usage:
    python -m scripts.tune_dqn_qmix --episodes 80 --datasets wdbc diabetes
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
import time

import numpy as np

from src.agents import AgentTeam
from src.environment.joint_environment import FeatureAugmentationEnv
from src.utils.data_loader import load_dataset


DQN_CANDIDATES = [
    {
        "name": "dqn_default",
        "learning_rate": 5e-4,
        "hidden_sizes": [64, 64],
        "target_update_freq": 100,
        "tau": 1.0,
        "batch_size": 64,
        "double_dqn": True,
    },
    {
        "name": "dqn_lr1e3_fast_target",
        "learning_rate": 1e-3,
        "hidden_sizes": [64, 64],
        "target_update_freq": 50,
        "tau": 1.0,
        "batch_size": 64,
        "double_dqn": True,
    },
    {
        "name": "dqn_lr3e4_soft_tau",
        "learning_rate": 3e-4,
        "hidden_sizes": [64, 64],
        "target_update_freq": 1,
        "tau": 0.05,
        "batch_size": 64,
        "double_dqn": True,
    },
    {
        "name": "dqn_wide128_64_soft_tau",
        "learning_rate": 5e-4,
        "hidden_sizes": [128, 64],
        "target_update_freq": 1,
        "tau": 0.05,
        "batch_size": 64,
        "double_dqn": True,
    },
    {
        "name": "dqn_lr1e4_batch32",
        "learning_rate": 1e-4,
        "hidden_sizes": [64, 64],
        "target_update_freq": 50,
        "tau": 1.0,
        "batch_size": 32,
        "double_dqn": True,
    },
    {
        "name": "dqn_lr5e4_batch128",
        "learning_rate": 5e-4,
        "hidden_sizes": [64, 64],
        "target_update_freq": 50,
        "tau": 1.0,
        "batch_size": 128,
        "double_dqn": True,
    },
]

QMIX_CANDIDATES = [
    {
        "name": "qmix_default",
        "learning_rate": 5e-4,
        "hidden_sizes": [64, 64],
        "mixing_embed_dim": 32,
        "hypernet_layers": 2,
        "hypernet_embed": 64,
        "target_update_freq": 100,
        "tau": 1.0,
        "batch_size": 64,
        "double_q": True,
    },
    {
        "name": "qmix_lr3e4_soft_tau",
        "learning_rate": 3e-4,
        "hidden_sizes": [64, 64],
        "mixing_embed_dim": 32,
        "hypernet_layers": 2,
        "hypernet_embed": 64,
        "target_update_freq": 1,
        "tau": 0.05,
        "batch_size": 64,
        "double_q": True,
    },
    {
        "name": "qmix_lr1e3_embed64",
        "learning_rate": 1e-3,
        "hidden_sizes": [64, 64],
        "mixing_embed_dim": 64,
        "hypernet_layers": 2,
        "hypernet_embed": 64,
        "target_update_freq": 50,
        "tau": 1.0,
        "batch_size": 64,
        "double_q": True,
    },
    {
        "name": "qmix_1layer_embed16_soft",
        "learning_rate": 5e-4,
        "hidden_sizes": [64, 64],
        "mixing_embed_dim": 16,
        "hypernet_layers": 1,
        "hypernet_embed": 32,
        "target_update_freq": 1,
        "tau": 0.05,
        "batch_size": 64,
        "double_q": True,
    },
    {
        "name": "qmix_wide128_64_soft_tau",
        "learning_rate": 5e-4,
        "hidden_sizes": [128, 64],
        "mixing_embed_dim": 32,
        "hypernet_layers": 2,
        "hypernet_embed": 64,
        "target_update_freq": 1,
        "tau": 0.05,
        "batch_size": 64,
        "double_q": True,
    },
    {
        "name": "qmix_lr1e4_batch32",
        "learning_rate": 1e-4,
        "hidden_sizes": [64, 64],
        "mixing_embed_dim": 32,
        "hypernet_layers": 2,
        "hypernet_embed": 64,
        "target_update_freq": 50,
        "tau": 1.0,
        "batch_size": 32,
        "double_q": True,
    },
]


def parse_args():

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--datasets", nargs="+", default=["wdbc", "diabetes"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--episodes", type=int, default=80)
    p.add_argument("--eps-decay", type=int, default=350)
    p.add_argument("--light", action="store_true")
    p.add_argument("--rf-n-jobs", type=int, default=1)
    p.add_argument("--workers", type=int, default=4,
                   help="parallel worker processes for candidate trials")
    p.add_argument("--out", default=os.path.join("results", "tuning"))
    return p.parse_args()


def _build_team(algo, hp, env, seed, eps_decay, feature_names):

    if algo == "dqn":
        from src.algorithms.dqn import DQNConfig, DQNLearner

        def cfg(s):
            return DQNConfig(
                seed=s,
                hidden_sizes=tuple(hp["hidden_sizes"]),
                learning_rate=hp["learning_rate"],
                batch_size=hp["batch_size"],
                warmup_steps=min(64, hp["batch_size"]),
                target_update_freq=hp["target_update_freq"],
                tau=hp["tau"],
                epsilon_decay_steps=eps_decay,
                double_dqn=hp["double_dqn"],
            )

        fl = DQNLearner(env.feature_state_dim, env.n_feature_actions, cfg(seed), "feature_agent")
        al = DQNLearner(env.augmentation_state_dim, env.n_augmentation_actions, cfg(seed + 1000), "augmentation_agent")
        return AgentTeam.from_env(env, fl, al, feature_names=feature_names)

    from src.algorithms.qmix import QMIXConfig, QMIXLearner

    cfg = QMIXConfig(
        seed=seed,
        hidden_sizes=tuple(hp["hidden_sizes"]),
        mixing_embed_dim=hp["mixing_embed_dim"],
        hypernet_layers=hp["hypernet_layers"],
        hypernet_embed=hp["hypernet_embed"],
        learning_rate=hp["learning_rate"],
        batch_size=hp["batch_size"],
        warmup_steps=min(64, hp["batch_size"]),
        target_update_freq=hp["target_update_freq"],
        tau=hp["tau"],
        epsilon_decay_steps=eps_decay,
        double_q=hp["double_q"],
    )
    qmix = QMIXLearner.from_env(env, cfg, name="qmix")
    fl, al = qmix.as_agent_learners()
    return AgentTeam.from_env(env, fl, al, feature_names=feature_names)


def evaluate_candidate(algo, hp, dataset, data, seed, episodes, eps_decay, light, rf_n_jobs):

    env = FeatureAugmentationEnv(
        data["X_train"], data["y_train"], data["X_val"], data["y_val"],
        light_mode=light, use_xai=True, rf_n_jobs=rf_n_jobs,
    )
    team = _build_team(algo, hp, env, seed, eps_decay, data["feature_names"])

    returns = []
    best_f1s = []
    baseline_val_f1 = None
    t0 = time.perf_counter()

    for ep in range(episodes):
        states, info = env.reset(seed=seed if ep == 0 else None)
        if baseline_val_f1 is None:
            baseline_val_f1 = float(info["macro_f1"])
        ep_ret, done = 0.0, False
        while not done:
            masks = info["action_masks"]
            actions = team.select_actions(states, masks, explore=True)
            next_states, reward, terminated, truncated, next_info = env.step(actions)
            team.observe(
                states, masks, actions, reward, next_states,
                next_info["action_masks"], terminated, truncated,
            )
            ep_ret += float(reward)
            states, info = next_states, next_info
            done = terminated or truncated
        team.end_episode()
        returns.append(ep_ret)
        best_f1s.append(float(info["best_f1"]))

    train_time_s = time.perf_counter() - t0

    # Greedy validation rollout (NEVER touches test set)
    states, info = env.reset(seed=seed)
    greedy_best_val = float(info["macro_f1"])
    greedy_features = int(info["selected_features"])
    greedy_syn = int(info["synthetic_count"])
    greedy_ret, done = 0.0, False
    while not done:
        actions = team.select_actions(states, info["action_masks"], explore=False)
        states, reward, terminated, truncated, info = env.step(actions)
        greedy_ret += float(reward)
        if info["macro_f1"] > greedy_best_val:
            greedy_best_val = float(info["macro_f1"])
            greedy_features = int(info["selected_features"])
            greedy_syn = int(info["synthetic_count"])
        done = terminated or truncated

    tail = max(1, episodes // 5)
    return {
        "algorithm": algo,
        "config_name": hp["name"],
        "dataset": dataset,
        "seed": seed,
        "episodes": episodes,
        "learning_rate": hp["learning_rate"],
        "hidden_sizes": str(hp["hidden_sizes"]),
        "batch_size": hp["batch_size"],
        "target_update_freq": hp["target_update_freq"],
        "tau": hp["tau"],
        "mixing_embed_dim": hp.get("mixing_embed_dim", ""),
        "hypernet_layers": hp.get("hypernet_layers", ""),
        "baseline_val_f1": baseline_val_f1,
        "greedy_val_f1": greedy_best_val,
        "val_f1_gain": greedy_best_val - baseline_val_f1,
        "greedy_return": greedy_ret,
        "avg_return_first20pct": float(np.mean(returns[:tail])),
        "avg_return_last20pct": float(np.mean(returns[-tail:])),
        "avg_best_f1_last20pct": float(np.mean(best_f1s[-tail:])),
        "selected_features": greedy_features,
        "synthetic_samples": greedy_syn,
        "train_time_s": round(train_time_s, 2),
    }


def plot_tuning_summary(rows, out_path):

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, algo in zip(axes, ("dqn", "qmix")):
        sub = [r for r in rows if r["algorithm"] == algo]
        names = []
        seen = set()
        for r in sub:
            if r["config_name"] not in seen:
                seen.add(r["config_name"])
                names.append(r["config_name"])

        mean_gains = [
            float(np.mean([r["val_f1_gain"] for r in sub if r["config_name"] == n]))
            for n in names
        ]
        colors = ["#1f77b4" if g == max(mean_gains) else "#7f7f7f" for g in mean_gains]
        y = np.arange(len(names))
        ax.barh(y, mean_gains, color=colors)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_yticks(y, names, fontsize=8)
        ax.set_xlabel("Mean Validation Macro-F1 Gain over Baseline")
        ax.set_title(f"{algo.upper()} Hyperparameter Tuning (Validation)")
        ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _run_candidate_task(task):

    algo, hp, dataset, seed, episodes, eps_decay, light, rf_n_jobs, parallel = task
    data = load_dataset(dataset, seed=seed)
    if parallel:
        import torch
        torch.set_num_threads(1)
    return evaluate_candidate(
        algo, hp, dataset, data,
        seed, episodes, eps_decay, light, rf_n_jobs,
    )


def main():

    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    tasks = []
    for algo, candidates in (("dqn", DQN_CANDIDATES), ("qmix", QMIX_CANDIDATES)):
        for hp in candidates:
            for ds in args.datasets:
                tasks.append((
                    algo, hp, ds, args.seed, args.episodes,
                    args.eps_decay, args.light, args.rf_n_jobs,
                    args.workers > 1,
                ))

    rows = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_run_candidate_task, t) for t in tasks]
            for fut in as_completed(futures):
                row = fut.result()
                rows.append(row)
                print(
                    f"[tune] {row['algorithm']} {row['config_name']:<26} {row['dataset']:<8} "
                    f"val_f1={row['greedy_val_f1']:.4f} (gain={row['val_f1_gain']:+.4f})  "
                    f"last20_ret={row['avg_return_last20pct']:+.4f}  t={row['train_time_s']:.1f}s",
                    flush=True,
                )
    else:
        datasets_data = {ds: load_dataset(ds, seed=args.seed) for ds in args.datasets}
        for algo, candidates in (("dqn", DQN_CANDIDATES), ("qmix", QMIX_CANDIDATES)):
            for hp in candidates:
                for ds in args.datasets:
                    row = evaluate_candidate(
                        algo, hp, ds, datasets_data[ds],
                        args.seed, args.episodes, args.eps_decay,
                        args.light, args.rf_n_jobs,
                    )
                    rows.append(row)
                    print(
                        f"[tune] {algo} {hp['name']:<26} {ds:<8} "
                        f"val_f1={row['greedy_val_f1']:.4f} (gain={row['val_f1_gain']:+.4f})  "
                        f"last20_ret={row['avg_return_last20pct']:+.4f}  t={row['train_time_s']:.1f}s",
                        flush=True,
                    )

    order_map = {
        (algo, hp["name"], ds): idx
        for idx, (algo, hp, ds, *_) in enumerate(tasks)
    }
    rows.sort(key=lambda r: order_map[(r["algorithm"], r["config_name"], r["dataset"])])

    csv_path = os.path.join(args.out, "tuning_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    best_configs = {}
    for algo, candidates in (("dqn", DQN_CANDIDATES), ("qmix", QMIX_CANDIDATES)):
        scored = []
        for hp in candidates:
            sub = [r for r in rows if r["algorithm"] == algo and r["config_name"] == hp["name"]]
            mean_val_f1 = float(np.mean([r["greedy_val_f1"] for r in sub]))
            mean_gain = float(np.mean([r["val_f1_gain"] for r in sub]))
            mean_last_ret = float(np.mean([r["avg_return_last20pct"] for r in sub]))
            scored.append((mean_gain, mean_val_f1, mean_last_ret, hp))
        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        best_gain, best_val, best_ret, best_hp = scored[0]
        best_configs[algo] = {
            "selected": best_hp,
            "mean_val_f1_gain": best_gain,
            "mean_greedy_val_f1": best_val,
            "mean_last20_return": best_ret,
            "ranking": [
                {
                    "name": item[3]["name"],
                    "mean_val_f1_gain": item[0],
                    "mean_greedy_val_f1": item[1],
                    "mean_last20_return": item[2],
                }
                for item in scored
            ],
        }

    with open(os.path.join(args.out, "best_configs.json"), "w", encoding="utf-8") as fh:
        json.dump(best_configs, fh, indent=2)

    plot_tuning_summary(rows, os.path.join(args.out, "tuning_comparison.png"))
    print(f"\nSaved tuning results to {args.out}")
    print("Best DQN:", best_configs["dqn"]["selected"]["name"],
          f"(mean gain {best_configs['dqn']['mean_val_f1_gain']:+.4f})")
    print("Best QMIX:", best_configs["qmix"]["selected"]["name"],
          f"(mean gain {best_configs['qmix']['mean_val_f1_gain']:+.4f})")


if __name__ == "__main__":
    main()
