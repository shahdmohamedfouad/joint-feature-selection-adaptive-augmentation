# PPO results (Phase 2, task 3)

Protocol: PPO with action masking on the joint feature-selection / augmentation
environment, default hyperparameters (lr 3e-4, 128 rollout steps, 300 episodes),
the team's original reward (`src/environment/reward.py`, unchanged), XAI on.
Datasets: `wdbc` and `diabetes`, seeds 42-51 (10 seeds each).

## What is in this folder

For every run `<run> = ppo_<dataset>_seed<seed>`:

| File | Contents |
|------|----------|
| `episodes_<run>.csv` | one row per training episode: cumulative reward, episode length, initial / final / best macro-F1, selected features, synthetic samples, termination reason, epsilon |
| `curve_<run>.png` | reward and F1 learning curves for the run |
| `update_log_<run>.json` | PPO diagnostics per update: loss, entropy, KL, clip fraction, value loss |
| `checkpoints/<run>/` | saved models: `feature_agent.pt/.json`, `augmentation_agent.pt/.json` |
| `logs/<run>.jsonl` | one JSON object per transition (state, action, reward, done) |

`final_results.csv` holds one row per run: validation and **test** metrics of the
greedy policy, next to the no-augmentation baseline for the same split.

## Reproducing

```
python -m scripts.train_ppo --datasets wdbc diabetes --seeds 42 43 44 45 46 47 48 49 50 51 \
    --episodes 300 --out results/ppo_10
python compare_results.py
```

The per-seed table and the Wilcoxon signed-rank tests (PPO vs baseline, PPO vs
random policy) are in `comparison.txt` at the repository root.
