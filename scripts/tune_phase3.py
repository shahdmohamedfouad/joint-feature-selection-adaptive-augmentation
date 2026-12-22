"""Hyper-parameter tuning for PPO and MAPPO, on VALIDATION data only.

    python -m scripts.tune_phase3 --episodes 100 --trials 6

Uses a tuning seed (7) that is not one of the final seeds. The score of a
trial is the mean best validation Macro-F1 of the last 20% of episodes.
The first trial is always the default settings. The test set is never read.
"""

import argparse
import json
import os

import numpy as np

from scripts.train_phase3 import (DATASETS, load_capped, make_env, make_team,
                                  train)
from scripts.train_ppo import write_csv

SPACE = {
    "ppo": {"learning_rate": [1e-4, 3e-4, 1e-3],
            "entropy_coef": [0.005, 0.01, 0.03],
            "rollout_steps": [64, 128],
            "clip_epsilon": [0.1, 0.2, 0.3]},
    "mappo": {"actor_lr": [1e-4, 3e-4, 1e-3],
              "critic_lr": [3e-4, 1e-3],
              "entropy_coef": [0.005, 0.01, 0.03],
              "rollout_steps": [64, 128],
              "clip_epsilon": [0.1, 0.2, 0.3]},
}


def sample_trials(space, n, seed=0):
    """Defaults first, then n-1 different random combinations."""
    rng = np.random.default_rng(seed)
    total = int(np.prod([len(v) for v in space.values()]))
    trials, seen = [{}], set()
    while len(trials) < min(n, total + 1):
        pick = {k: v[rng.integers(len(v))] for k, v in space.items()}
        key = tuple(pick.values())
        if key not in seen:
            seen.add(key)
            trials.append(pick)
    return trials


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--algos", nargs="+", choices=list(SPACE), default=list(SPACE))
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--trials", type=int, default=6)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--light", action="store_true")
    p.add_argument("--max-train-rows", type=int, default=10000)
    p.add_argument("--out", default=os.path.join("results", "phase3_tuning"))
    args = p.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    best_path = os.path.join(args.out, "best_params.json")
    best = {}
    if os.path.exists(best_path):
        with open(best_path, encoding="utf-8") as handle:
            best = json.load(handle)

    for dataset in args.datasets:
        data = load_capped(dataset, args.seed, args.max_train_rows)
        for algo in args.algos:
            scored = []
            for number, params in enumerate(sample_trials(SPACE[algo], args.trials)):
                print(f"[tune] {algo} {dataset} trial {number} {params}", flush=True)
                env = make_env(data, args.light)
                team = make_team(algo, env, args.seed, params, data["feature_names"])
                rows = train(env, team, args.episodes, args.seed)
                tail = rows[-max(1, len(rows) // 5):]
                scored.append({
                    "trial": number, "params": json.dumps(params),
                    "val_score": float(np.mean([r["best_f1"] for r in tail])),
                    "return": float(np.mean([r["cumulative_reward"] for r in tail]))})
            write_csv(os.path.join(args.out, f"trials_{algo}_{dataset}.csv"), scored)
            winner = max(scored, key=lambda r: (r["val_score"], r["return"]))
            best.setdefault(algo, {})[dataset] = json.loads(winner["params"])
            with open(best_path, "w", encoding="utf-8") as handle:
                json.dump(best, handle, indent=2)

    print(f"Best settings: {best_path}")


if __name__ == "__main__":
    main()
