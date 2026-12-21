# DQN Phase 2 results - verification

Checked the runs in `results/dqn/`, `results/dqn_random/` and `results/dqn_vanilla/`
(seeds 42-44, 300 episodes, full environment with XAI state blocks on) against the
training logs, the per-episode CSVs and `final_results.csv`.

## 1. The agents train, and Q moves

From `update_log_dqn_*.json` (mean of the first 10% vs the last 10% of updates):

| run | Huber loss | TD error | mean Q |
|-----|-----------|----------|--------|
| dqn_diabetes_seed42 | 0.093 -> 0.002 | 0.328 -> 0.047 | -0.014 -> +0.183 |
| dqn_wdbc_seed42 | 0.122 -> 0.124 | 0.318 -> 0.311 | +0.487 -> +1.973 |

Exploration decays as configured (epsilon 1.00 -> 0.05), so the policy is greedy for
most of the second half of every run. Episode returns improve over training in 5 of the 6
runs, e.g. diabetes seed 42: -0.088 -> -0.030 averaged over the first / last 30 episodes.
The exception is wdbc seed 43, where the average return is essentially flat
(-0.0156 -> -0.0159).

## 2. The greedy policy beats the baseline

Test macro-F1, mean over seeds 42-44, greedy policy vs the no-augmentation
Random Forest on the same split:

| dataset | DQN | baseline | delta |
|---------|-----|----------|-------|
| wdbc | 0.9751 | 0.9581 | +0.0171 |
| diabetes | 0.7101 | 0.6969 | +0.0133 |

Per seed, wdbc: 1.0000 vs 0.9748, 0.9629 vs 0.9629, 0.9624 vs 0.9365.
Per seed, diabetes: 0.7489 vs 0.7057, 0.6946 vs 0.7222, 0.6869 vs 0.6627.

## 3. Notes for the write-up

- Every episode ends on the patience counter (`no_improvement`), not on a step budget,
  so the terminal bonus is measured at the last step before the patience cut-off.
- On diabetes the within-episode macro-F1 usually ends slightly below where the episode
  started, so most of the learning shows up as stopping sooner (fewer penalties) rather
  than as raising F1 inside an episode. The held-out result above is still above baseline.
- The augmentation agent's values stay small and tighten over training (Huber loss -> 0.000,
  TD error -> 0.01, max Q -> 0.03-0.07), so it separates the augmentation levels only weakly.
  Its policy still varies the level across steps: see the action counts in `summary.md` and the
  greedy trajectory in `evaluation/`.
