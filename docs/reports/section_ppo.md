# PPO Implementation (Member 3)

*Section for the Phase 2 report. All numbers come from `results/ppo_10`, `results/random_10` and `results/random_diab_extra` (10 seeds, 42-51, per dataset), which are in the Phase 2 Google Drive folder and not in the repository. Code: `src/algorithms/ppo.py`, `src/algorithms/rollout_buffer.py`, `scripts/train_ppo.py`, `tests/test_ppo.py`.*

## 1. Overview

Proximal Policy Optimization (PPO) is used as the on-policy learner for both agents of the joint system. Each agent (Feature Selection Agent and Augmentation Agent) gets its own `PPOLearner`, with its own actor-critic network, rollout buffer and updates. The two agents act together on the shared environment and receive the same shared reward, so they learn independently while being coupled through the environment. PPO plugs into the common learner interface of `docs/spec.md` (`select_action`, `observe`, `end_episode`, `save`).

## 2. Algorithm and implementation

| Component | Implementation |
|---|---|
| Network | Separate actor and critic MLPs, 2 hidden layers of 64 units, tanh, orthogonal initialisation (actor output gain 0.01) |
| Action masking | Invalid actions get logit -1e9 before the softmax, in action selection and in the update, so they have probability 0 and receive no gradient. Greedy mode takes the argmax of the masked logits |
| Rollout buffer | Stores state, mask, action, log-probability, value, reward, next value and the terminated / truncated flags |
| Advantage estimation | GAE (gamma = 0.99, lambda = 0.95). The recursion is cut at every episode end, so advantages never leak between episodes |
| Bootstrapping | Terminated: future value 0. Truncated or running: bootstrap from V(next state) |
| Objective | Clipped surrogate (epsilon = 0.2) + 0.5 * value loss - 0.01 * entropy (computed over valid actions only) |
| Optimisation | Adam (lr 3e-4), 10 epochs per update, minibatch 64, gradient clipping 0.5, advantages normalised per minibatch |
| Update schedule | At the end of an episode, once at least 128 transitions are stored (keeps every rollout on-policy) |
| Persistence | `save` writes `<path>.pt` (weights, optimiser) and `<path>.json` (settings); `PPOLearner.load` restores it |

State and action spaces come from the environment: for Breast Cancer the feature agent has a 122-dimensional state and 31 actions, and the augmentation agent a 9-dimensional state and 25 actions (Diabetes: 34 states / 9 actions and 9 / 25). The shared reward is the one defined by Member 5 (change in validation Macro-F1 minus small penalties).

## 3. Experimental setup

* Datasets: Breast Cancer (WDBC) and Pima Diabetes, stratified train / validation / test splits, 10 seeds (42-51) each.
* 300 training episodes per run, default PPO hyper-parameters (table above), full environment mode with XAI state blocks (SHAP, weak regions) enabled. Both agents use PPO.
* Training uses the validation set only. After training, the greedy policy is run once; the configuration with the best validation Macro-F1 is retrained and evaluated **once** on the held-out test set.
* Comparisons: **Baseline** = Random Forest on the original training data with all features (no augmentation). **Random** = a masked random policy for both agents, run with the same environment, seeds and budget (the lower bound a learning agent must beat).

## 4. Results

### 4.1 Test performance (mean ± std over 10 seeds)

| Dataset | Metric | PPO | Baseline | Random |
|---|---|---|---|---|
| WDBC | Macro-F1 | **0.9700 ± 0.0207** | 0.9600 ± 0.0234 | 0.9601 ± 0.0268 |
| WDBC | Balanced accuracy | **0.9689 ± 0.0221** | 0.9583 ± 0.0241 | 0.9602 ± 0.0278 |
| WDBC | G-mean | **0.9686 ± 0.0225** | 0.9579 ± 0.0245 | 0.9598 ± 0.0282 |
| WDBC | AUC-PR | **0.9883 ± 0.0140** | 0.9864 ± 0.0146 | 0.9874 ± 0.0144 |
| Diabetes | Macro-F1 | 0.7407 ± 0.0394 | 0.7401 ± 0.0354 | 0.7301 ± 0.0370 |
| Diabetes | Balanced accuracy | 0.7333 ± 0.0384 | 0.7309 ± 0.0350 | 0.7229 ± 0.0376 |
| Diabetes | G-mean | 0.7201 ± 0.0426 | 0.7145 ± 0.0403 | 0.7073 ± 0.0448 |
| Diabetes | AUC-PR | 0.7226 ± 0.0499 | 0.7331 ± 0.0485 | 0.7082 ± 0.0490 |

### 4.2 Paired comparison per seed (Wilcoxon signed-rank, two-sided)

| Dataset | Comparison (Macro-F1) | Mean difference | Wins / ties / losses | p |
|---|---|---|---|---|
| WDBC | PPO - Baseline | +0.0100 | 6 / 4 / 0 | 0.031 |
| WDBC | PPO - Random | +0.0099 | 6 / 3 / 1 | 0.156 |
| Diabetes | PPO - Baseline | +0.0006 | 4 / 0 / 6 | 0.922 |
| Diabetes | PPO - Random | +0.0106 | 7 / 0 / 3 | 0.322 |

On WDBC, PPO improves over the baseline on all four metrics (p = 0.031 for each, uncorrected for multiple tests, so this is preliminary evidence). On Diabetes there is no measurable difference from the baseline. PPO is not significantly better than the random policy on the test set in either dataset.

### 4.3 Evidence of learning during training

The average cumulative reward of the first 10 % of episodes is compared with the last 10 % (higher is better; rewards are negative because the per-step penalties are small but constant).

| Dataset | Policy | First 10 % | Last 10 % | Improvement | Seeds improved |
|---|---|---|---|---|---|
| WDBC | PPO | -0.0179 | -0.0124 | +0.0056 | 9 / 10 |
| WDBC | Random | -0.0171 | -0.0178 | -0.0007 | 3 / 10 |
| Diabetes | PPO | -0.0755 | -0.0282 | +0.0473 | 9 / 10 |
| Diabetes | Random | -0.0696 | -0.0662 | +0.0033 | 7 / 10 |

The improvement of PPO is significantly larger than that of the random policy (paired Wilcoxon on per-seed improvements: p = 0.004 on WDBC, p = 0.006 on Diabetes). This is the clearest evidence that the PPO agents learn: the random policy does not improve, as expected, while PPO does in 9 of 10 seeds on both datasets. The learning curves for every run are in `results/ppo_10/curve_*.png` in the Phase 2 Google Drive folder; one example (Diabetes, seed 46) is shown below.

![PPO learning curve, Diabetes seed 46](figures/curve_ppo_diabetes_seed46.png)

### 4.4 Behaviour of the trained agents

| Dataset | Policy | Selected features | Synthetic samples | Episode length |
|---|---|---|---|---|
| WDBC | PPO | 29.6 / 30 | 26.5 | 7.44 |
| WDBC | Random | 28.2 / 30 | 20.2 | 7.23 |
| Diabetes | PPO | 7.4 / 8 | 82.1 | 7.82 |
| Diabetes | Random | 7.4 / 8 | 23.0 | 7.15 |

On WDBC, PPO almost always keeps all features, so its gain over the baseline comes mostly from augmentation. On Diabetes it adds clearly more synthetic samples than the random policy (82 vs 23) without a test improvement. The median training time was about 14 minutes per run on WDBC and 19 minutes on Diabetes (CPU, 300 episodes, both agents). Per-step decisions are logged in `results/ppo_10/logs/*.jsonl` in the Phase 2 Google Drive folder.

## 5. Limitations

* **Small test sets.** The test sets are small, so a single changed prediction moves Macro-F1 by about 0.01. Differences of that size are within noise on a single seed; this is why 10 seeds are reported.
* **Validation-test gap on Diabetes.** The selected configuration has a validation Macro-F1 of about 0.76 but a test Macro-F1 of 0.74. The best step is chosen on validation, so it is slightly optimistic.
* **Few PPO updates.** With about 8 steps per episode and a rollout of 128 transitions, each agent receives only about 15-20 PPO updates in 300 episodes. A shorter rollout, more episodes and tuning of the learning rate and entropy coefficient (on the validation set only) were not explored and may improve results.
* **Ceiling effect on WDBC.** The baseline Macro-F1 is already about 0.96, leaving little room for improvement.
* **Statistics.** p-values are not corrected for multiple comparisons; the comparison with the random policy on test data is not significant.

## 6. Conclusion

PPO with action masking was implemented and trained for both agents on two datasets over 10 seeds. The agents demonstrably learn during training, much more than the random policy does. On WDBC the trained policy gives a small, statistically significant improvement over the no-augmentation baseline on all reported metrics. On Diabetes the result is statistically indistinguishable from the baseline. The comparison with DQN is performed in the evaluation section.
