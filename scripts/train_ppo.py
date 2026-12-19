"""Train the two PPO agents (feature + augmentation) on the joint environment.

Usage (from the project root):

    python -m scripts.train_ppo --light --episodes 20 --datasets wdbc    # smoke test
    python -m scripts.train_ppo --episodes 300                           # full run
    python -m scripts.train_ppo --random --episodes 300                  # random-policy floor

For every dataset / seed it writes, under ``--out`` (default results/ppo):

    episodes_<run>.csv        one row per training episode
    curve_<run>.png           reward / F1 learning curves
    checkpoints/<run>/        feature_agent.pt/.json, augmentation_agent.pt/.json
    final_results.csv         one row per run: validation + TEST metrics of the
                              greedy policy, next to the no-augmentation baseline
    logs/<run>.jsonl          one JSON object per transition (spec section 9)
    update_log_<run>.json     PPO loss / entropy / KL per update
"""

import argparse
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
    p.add_argument("--no-xai", action="store_true", help="zero XAI state blocks")
    p.add_argument("--random", action="store_true",
                   help="use the random masked learner (sanity floor)")
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--log-observations", action="store_true",
                   help="also store states and masks in the transition log (big)")
    p.add_argument("--out", default=os.path.join("results", "ppo"))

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

    from src.algorithms.ppo import PPOConfig, PPOLearner

    def cfg(s):
        return PPOConfig(seed=s, learning_rate=args.lr,
                         rollout_steps=args.rollout_steps,
                         entropy_coef=args.entropy_coef)

    return (
        PPOLearner(env.feature_state_dim, env.n_feature_actions,
                   cfg(seed), "feature_agent"),
        PPOLearner(env.augmentation_state_dim, env.n_augmentation_actions,
                   cfg(seed + 1000), "augmentation_agent"),
    )


def run_training(args, dataset, seed, data, out_dir):

    run_id = f"{'random' if args.random else 'ppo'}_{dataset}_seed{seed}"

    env = FeatureAugmentationEnv(
        data["X_train"], data["y_train"], data["X_val"], data["y_val"],
        light_mode=args.light, use_xai=not args.no_xai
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
                    "algorithm": "random" if args.random else "ppo",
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

            rows.append({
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
            })

            if (episode + 1) % 10 == 0 or episode == 0:

                recent = rows[-10:]

                print(f"[{run_id}] ep {episode + 1}/{args.episodes}  "
                      f"return(avg10)={np.mean([r['cumulative_reward'] for r in recent]):+.4f}  "
                      f"best_f1(avg10)={np.mean([r['best_f1'] for r in recent]):.4f}")

    train_time = time.perf_counter() - start

    ckpt_dir = os.path.join(out_dir, "checkpoints", run_id)

    team.save(ckpt_dir)

    write_csv(os.path.join(out_dir, f"episodes_{run_id}.csv"), rows)

    if not args.random:

        with open(os.path.join(out_dir, f"update_log_{run_id}.json"), "w") as h:

            json.dump({"feature_agent": fl.update_log,
                       "augmentation_agent": al.update_log}, h, indent=2)

    plot_curves(rows, os.path.join(out_dir, f"curve_{run_id}.png"), run_id)

    result = greedy_evaluation(env, team, data, seed)

    result.update(run_id=run_id, dataset=dataset, seed=seed,
                  algorithm="random" if args.random else "ppo",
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
            n_estimators=env.n_estimators, random_state=seed, n_jobs=1
        ).fit(X[:, mask], y)

        return evaluate_model(model, data["X_test"][:, mask], data["y_test"])

    agent_test = fit_and_test(best["X"], best["y"], best["mask"])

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


def main():

    args = parse_args()

    os.makedirs(args.out, exist_ok=True)

    results = []

    for dataset in args.datasets:

        for seed in args.seeds:

            data = load_dataset(dataset, seed=seed)

            results.append(run_training(args, dataset, seed, data, args.out))

    write_csv(os.path.join(args.out, "final_results.csv"),
              [to_jsonable(r) for r in results])

    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":

    main()
