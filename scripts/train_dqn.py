"""Train the two DQN agents (feature + augmentation) on the joint environment.

Usage (from the project root):

    python -m scripts.train_dqn --light --episodes 20 --datasets wdbc    # smoke test
    python -m scripts.train_dqn --episodes 300                           # full run
    python -m scripts.train_dqn --random --episodes 300                  # random-policy floor

For every dataset / seed it writes, under ``--out`` (default results/dqn):

    episodes_<run>.csv        one row per training episode
    curve_<run>.png           reward / F1 learning curves
    checkpoints/<run>/        feature_agent.pt/.json, augmentation_agent.pt/.json
    final_results.csv         one row per run: validation + TEST metrics of the
                              greedy policy, next to the no-augmentation baseline
    logs/<run>.jsonl          one JSON object per transition (spec section 9)
    update_log_<run>.json     DQN loss / Q-value / TD-error / epsilon per update
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.agents import AgentTeam, RandomMaskedLearner
from src.environment.joint_environment import FeatureAugmentationEnv
from src.evaluation.evaluator import evaluate_model
from src.utils.data_loader import load_dataset


def parse_args():

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])

    p.add_argument("--datasets", nargs="+", default=["wdbc", "diabetes"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--light", action="store_true", help="light mode (fast)")
    p.add_argument("--no-xai", action="store_true",
                   help="No-XAI-State ablation (use_xai=False and strip XAI blocks)")
    p.add_argument("--zero-xai", action="store_true",
                   help="zero XAI state blocks instead of stripping them")
    p.add_argument("--random", action="store_true",
                   help="use the random masked learner (sanity floor)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-size", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=64)
    p.add_argument("--target-update", type=int, default=100)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--hidden-sizes", type=int, nargs="+", default=[64, 64])
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay", type=int, default=1200)
    p.add_argument("--double-dqn", action="store_true",
                   help="use Double DQN target action selection (default)")
    p.add_argument("--vanilla-dqn", action="store_true",
                   help="disable Double DQN (standard DQN target max)")
    p.add_argument("--rf-n-jobs", type=int, default=1,
                   help="RandomForest n_jobs inside the environment")
    p.add_argument("--max-train-rows", type=int, default=0,
                   help="optional cap on majority rows for huge datasets (0 = full)")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel worker processes across (dataset, seed) runs")
    p.add_argument("--log-observations", action="store_true",
                   help="also store states and masks in the transition log (big)")
    p.add_argument("--out", default=os.path.join("results", "dqn"))

    return p.parse_args()


def to_jsonable(value):

    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def make_learners(args, env, seed):

    if args.random:
        return RandomMaskedLearner(seed), RandomMaskedLearner(seed + 1000)

    from src.algorithms.dqn import DQNConfig, DQNLearner
    from src.algorithms.no_xai import NoXAILearnerAdapter, no_xai_state_dims

    strip_xai = bool(args.no_xai and not args.zero_xai)
    if strip_xai:
        f_dim, a_dim = no_xai_state_dims(env.n_features, env.n_classes)
    else:
        f_dim, a_dim = env.feature_state_dim, env.augmentation_state_dim

    def cfg(s):
        return DQNConfig(
            seed=s,
            hidden_sizes=tuple(args.hidden_sizes),
            learning_rate=args.lr,
            gamma=args.gamma,
            batch_size=args.batch_size,
            buffer_capacity=args.buffer_size,
            warmup_steps=args.warmup,
            target_update_freq=args.target_update,
            tau=args.tau,
            epsilon_start=args.eps_start,
            epsilon_end=args.eps_end,
            epsilon_decay_steps=args.eps_decay,
            double_dqn=not args.vanilla_dqn,
        )

    fl = DQNLearner(f_dim, env.n_feature_actions, cfg(seed), "feature_agent")
    al = DQNLearner(a_dim, env.n_augmentation_actions, cfg(seed + 1000), "augmentation_agent")

    if strip_xai:
        fl = NoXAILearnerAdapter(fl, "feature_agent", env.n_features, env.n_classes)
        al = NoXAILearnerAdapter(al, "augmentation_agent", env.n_features, env.n_classes)

    return fl, al


def _maybe_subsample_env_data(X, y, max_rows, seed):
    """Retain all minority rows and cap majority rows when max_rows > 0."""

    if not max_rows or len(y) <= max_rows:
        return X, y

    classes, counts = np.unique(y, return_counts=True)
    majority_class = classes[int(np.argmax(counts))]
    rng = np.random.default_rng(seed)

    keep_parts = [np.flatnonzero(y != majority_class)]
    maj_idx = np.flatnonzero(y == majority_class)
    n_maj_keep = max(1, max_rows - len(keep_parts[0]))
    if len(maj_idx) > n_maj_keep:
        keep_parts.append(rng.choice(maj_idx, size=n_maj_keep, replace=False))
    else:
        keep_parts.append(maj_idx)

    idx = np.sort(np.concatenate(keep_parts))
    return X[idx], y[idx]


def run_training(args, dataset, seed, data, out_dir):

    suffix = "_noxai" if args.no_xai else ""
    run_id = f"{'random' if args.random else 'dqn'}{suffix}_{dataset}_seed{seed}"

    X_tr, y_tr = _maybe_subsample_env_data(
        data["X_train"], data["y_train"], args.max_train_rows, seed
    )
    X_va, y_va = _maybe_subsample_env_data(
        data["X_val"], data["y_val"], args.max_train_rows, seed + 1
    )

    env = FeatureAugmentationEnv(
        X_tr, y_tr, X_va, y_va,
        light_mode=args.light,
        use_xai=not args.no_xai,
        rf_n_jobs=args.rf_n_jobs,
    )

    fl, al = make_learners(args, env, seed)

    team = AgentTeam.from_env(env, fl, al, feature_names=data["feature_names"])

    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)

    log_path = os.path.join(out_dir, "logs", f"{run_id}.jsonl")

    rows = []

    start = time.perf_counter()

    with open(log_path, "w", encoding="utf-8") as log:

        for episode in range(args.episodes):

            ep_start = time.perf_counter()

            states, info = env.reset(seed=seed if episode == 0 else None)

            initial_f1 = info["macro_f1"]

            total_reward, step_count, done = 0.0, 0, False

            while not done:

                masks = info["action_masks"]

                actions = team.select_actions(states, masks)

                prev_mask = info["feature_mask"]

                next_states, reward, terminated, truncated, next_info = env.step(actions)

                team.observe(states, masks, actions, reward, next_states,
                             next_info["action_masks"], terminated, truncated)

                record = {
                    "run_id": run_id, "dataset": dataset,
                    "algorithm": "random" if args.random else "dqn",
                    "seed": seed, "mode": "light" if args.light else "full",
                    "episode": episode, "step": step_count,
                    "actions": actions,
                    "decision": team.describe_actions(
                        actions, feature_mask_before=prev_mask,
                        effective_amount=next_info["effective_amount"]),
                    "reward": reward,
                    "info": {k: v for k, v in next_info.items()
                             if k != "action_masks"},
                }

                if args.log_observations:
                    record.update(states=states, masks=masks,
                                  next_states=next_states,
                                  next_masks=next_info["action_masks"])

                log.write(json.dumps(to_jsonable(record)) + "\n")

                total_reward += float(reward)       # shared reward, counted once

                step_count += 1

                states, info = next_states, next_info

                done = terminated or truncated

            team.end_episode()

            row = {
                "episode": episode,
                "cumulative_reward": total_reward,
                "length": step_count,
                "initial_f1": initial_f1,
                "final_f1": info["macro_f1"],
                "best_f1": info["best_f1"],
                "selected_features": info["selected_features"],
                "synthetic_samples": info["synthetic_count"],
                "elapsed_s": time.perf_counter() - ep_start,
                "termination_reason": info["termination_reason"],
            }
            if not args.random:
                row["epsilon"] = fl.current_epsilon()
            rows.append(row)

            if (episode + 1) % 10 == 0 or episode == 0:

                recent = rows[-10:]
                eps_note = f"  eps={fl.current_epsilon():.3f}" if not args.random else ""

                print(f"[{run_id}] ep {episode + 1}/{args.episodes}  "
                      f"return(avg10)={np.mean([r['cumulative_reward'] for r in recent]):+.4f}  "
                      f"best_f1(avg10)={np.mean([r['best_f1'] for r in recent]):.4f}"
                      f"{eps_note}",
                      flush=True)

    train_time = time.perf_counter() - start

    ckpt_dir = os.path.join(out_dir, "checkpoints", run_id)

    team.save(ckpt_dir)

    write_csv(os.path.join(out_dir, f"episodes_{run_id}.csv"), rows)

    if not args.random:

        with open(os.path.join(out_dir, f"update_log_{run_id}.json"), "w", encoding="utf-8") as h:

            json.dump({"feature_agent": fl.update_log,
                       "augmentation_agent": al.update_log}, h, indent=2)

        plot_diagnostics(fl.update_log, al.update_log,
                         os.path.join(out_dir, f"diagnostics_{run_id}.png"), run_id)

    plot_curves(rows, os.path.join(out_dir, f"curve_{run_id}.png"), run_id)

    result = greedy_evaluation(env, team, data, seed)

    result.update(run_id=run_id, dataset=dataset, seed=seed,
                  algorithm="random" if args.random else "dqn",
                  episodes=args.episodes, train_time_s=train_time,
                  avg_return_first10pct=window_mean(rows, "cumulative_reward", first=True),
                  avg_return_last10pct=window_mean(rows, "cumulative_reward", first=False),
                  avg_episode_length=float(np.mean([r["length"] for r in rows])))

    return result


def window_mean(rows, key, first):

    n = max(1, len(rows) // 10)

    part = rows[:n] if first else rows[-n:]

    return float(np.mean([r[key] for r in part]))


def greedy_evaluation(env, team, data, seed):
    """Run the trained policy greedily; keep the best-VALIDATION configuration;
    evaluate it ONCE on the held-out test set. Test data never enters the env."""

    states, info = env.reset(seed=seed)

    best = {"val_f1": info["macro_f1"], "mask": env.feature_mask.copy(),
            "X": env.X_train.copy(), "y": env.y_train.copy(),
            "added": int(info["synthetic_count"])}

    done = False

    while not done:

        actions = team.select_actions(states, info["action_masks"], explore=False)

        states, _, terminated, truncated, info = env.step(actions)

        if info["macro_f1"] > best["val_f1"]:

            best = {"val_f1": info["macro_f1"], "mask": env.feature_mask.copy(),
                    "X": env.X_train.copy(), "y": env.y_train.copy(),
                    "added": int(info["synthetic_count"])}

        done = terminated or truncated

    def fit_and_test(X, y, mask):

        model = RandomForestClassifier(
            n_estimators=env.n_estimators, random_state=seed, n_jobs=env.rf_n_jobs
        ).fit(X[:, mask], y)

        return evaluate_model(model, data["X_test"][:, mask], data["y_test"])

    n_env_orig = len(env.X_train_original)
    if n_env_orig < len(data["X_train"]):
        X_syn = best["X"][n_env_orig:]
        y_syn = best["y"][n_env_orig:]
        X_final = np.vstack([data["X_train"], X_syn]) if len(X_syn) else data["X_train"]
        y_final = np.concatenate([data["y_train"], y_syn]) if len(y_syn) else data["y_train"]
    else:
        X_final, y_final = best["X"], best["y"]

    agent_test = fit_and_test(X_final, y_final, best["mask"])

    all_features = np.ones(env.n_features, dtype=bool)

    base_test = fit_and_test(data["X_train"], data["y_train"], all_features)

    out = {
        "val_macro_f1": best["val_f1"],
        "selected_features": int(best["mask"].sum()),
        "total_features": env.n_features,
        "synthetic_samples": best["added"],
    }

    for key in ("macro_f1", "balanced_accuracy", "g_mean", "auc_pr"):

        out[f"test_{key}"] = agent_test[key]

        out[f"baseline_test_{key}"] = base_test[key]

    return out


def write_csv(path, rows):

    if not rows:
        return

    with open(path, "w", newline="", encoding="utf-8") as handle:

        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))

        writer.writeheader()

        writer.writerows(rows)


def plot_curves(rows, path, title):

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def smooth(values, window=20):
        values = np.asarray(values, dtype=float)
        if len(values) < window:
            return values
        return np.convolve(values, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ret = [r["cumulative_reward"] for r in rows]
    f1 = [r["best_f1"] for r in rows]

    axes[0].plot(ret, alpha=0.3, label="episode")
    axes[0].plot(np.arange(len(smooth(ret))) + (len(ret) - len(smooth(ret))),
                 smooth(ret), label="moving avg (20)")
    axes[0].set_title("Cumulative shared reward")
    axes[0].set_xlabel("episode")
    axes[0].legend()

    axes[1].plot(f1, alpha=0.3, label="episode")
    axes[1].plot(np.arange(len(smooth(f1))) + (len(f1) - len(smooth(f1))),
                 smooth(f1), label="moving avg (20)")
    axes[1].set_title("Best validation Macro-F1")
    axes[1].set_xlabel("episode")
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_diagnostics(feature_log, aug_log, path, title):

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not feature_log and not aug_log:
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

    for log, label in ((feature_log, "feature_agent"), (aug_log, "augmentation_agent")):
        if not log:
            continue
        steps = [r["update"] for r in log]
        axes[0].plot(steps, [r["loss"] for r in log], alpha=0.8, label=label)
        axes[1].plot(steps, [r["mean_q"] for r in log], alpha=0.8, label=label)
        axes[2].plot(steps, [r["td_error"] for r in log], alpha=0.8, label=label)

    axes[0].set_title("Huber Loss")
    axes[0].set_xlabel("update")
    axes[0].legend()

    axes[1].set_title("Mean Q-value")
    axes[1].set_xlabel("update")
    axes[1].legend()

    axes[2].set_title("Mean |TD Error|")
    axes[2].set_xlabel("update")
    axes[2].legend()

    fig.suptitle(f"DQN Diagnostics: {title}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_final_results(path, new_rows):

    existing = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8-sig") as handle:
            existing = list(csv.DictReader(handle))

    by_id = {r["run_id"]: r for r in existing if "run_id" in r}
    for r in new_rows:
        by_id[r["run_id"]] = r

    merged = sorted(
        by_id.values(),
        key=lambda r: (str(r.get("dataset", "")), int(r.get("seed", 0))),
    )
    write_csv(path, merged)


def _run_worker(task):

    args, dataset, seed, parallel = task
    if parallel:
        import torch
        torch.set_num_threads(1)
    data = load_dataset(dataset, seed=seed)
    return run_training(args, dataset, seed, data, args.out)


def main():

    args = parse_args()

    os.makedirs(args.out, exist_ok=True)

    tasks = [(args, ds, s, args.workers > 1) for ds in args.datasets for s in args.seeds]
    results = []
    final_csv = os.path.join(args.out, "final_results.csv")

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_run_worker, t) for t in tasks]
            for fut in as_completed(futures):
                results.append(fut.result())
                results.sort(key=lambda r: (r["dataset"], int(r["seed"])))
                write_final_results(final_csv, [to_jsonable(r) for r in results])
    else:
        for dataset in args.datasets:
            for seed in args.seeds:
                data = load_dataset(dataset, seed=seed)
                results.append(run_training(args, dataset, seed, data, args.out))
                write_final_results(final_csv, [to_jsonable(r) for r in results])

    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":

    main()
