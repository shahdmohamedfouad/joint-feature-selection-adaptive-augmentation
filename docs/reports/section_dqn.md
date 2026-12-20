# DQN Implementation (Member 2)

*Section for the Phase 2 report. All numbers come from `results/dqn/` (Double DQN, seeds 42–44 per dataset), `results/dqn_random/` (masked random policy, seeds 42–44 per dataset), and `results/dqn_vanilla/` (vanilla DQN ablation, seed 42 per dataset). Code: `src/algorithms/dqn.py`, `src/algorithms/replay_buffer.py`, `scripts/train_dqn.py`, `scripts/evaluate_dqn.py`, `scripts/summarize_dqn.py`, `tests/test_dqn.py`.*

## 1. Overview

Deep Q-Network (DQN) is used as the off-policy, value-based learner for both cooperative agents of the joint framework. Each agent (Feature Selection Agent and Augmentation Agent) is driven by its own independent `DQNLearner`, with separate online Q-networks, frozen target networks, experience replay buffers, and gradient updates. Both agents act simultaneously on the shared environment (`FeatureAugmentationEnv`) and receive the same scalar shared reward, coupling their policies through the environment dynamics. `DQNLearner` implements the shared learner interface from `docs/spec.md` Section 8 (`select_action`, `observe`, `end_episode`, `save`, `load`).

## 2. Algorithm and implementation

| Component | Implementation |
|---|---|
| Network architecture | Online `QNetwork` and frozen `target_net` MLPs: 2 hidden layers of 64 units, ReLU activations, orthogonal initialization |
| Action masking | Invalid actions are masked with `-1e9` in `masked_q_values` before `argmax` (greedy selection and TD target calculation); $\varepsilon$-greedy exploration samples uniformly from valid action indices (`np.flatnonzero(action_mask)`) |
| Replay buffer | NumPy-only fixed-capacity ring buffer (`ReplayBuffer`, capacity 10,000) storing `(state, mask, action, reward, next_state, next_mask, terminated, truncated)` and rejecting masked actions or non-finite inputs |
| TD target & Double DQN | Double DQN by default (`double_dqn=True`): online `q_net` selects the maximizing valid next action and `target_net` evaluates it; `--vanilla-dqn` switches to standard `target_net` max |
| Bootstrapping | Terminated transitions zero the future return (`(~terminated).float()`); truncated transitions bootstrap from the masked target Q-value |
| Exploration | Linear $\varepsilon$-greedy decay from $\varepsilon_{\text{start}} = 1.0$ to $\varepsilon_{\text{end}} = 0.05$ over 1,200 environment steps |
| Optimization | Smooth L1 (Huber) loss, Adam (`lr = 5e-4`), minibatch size 64 after 64-step warmup, gradient norm clipping at 10.0, hard target-network sync every 100 updates |
| Persistence | `save` writes `<path>.pt` (online/target weights, optimizer state, step/update counters) and `<path>.json` (settings); `DQNLearner.load` restores the learner |

State and action dimensions follow the environment contract: for Breast Cancer (WDBC), the feature agent has a 122-dimensional state and 31 actions, and the augmentation agent has a 9-dimensional state and 25 actions; for Pima Diabetes, the feature agent has a 34-dimensional state and 9 actions, and the augmentation agent has a 9-dimensional state and 25 actions.

## 3. Experimental setup

* **Datasets:** Breast Cancer Wisconsin Diagnostic (`wdbc`) and Pima Indians Diabetes (`diabetes`), using `load_dataset(name, seed)` with stratified 70/15/15 train/validation/test splits across seeds `42, 43, 44`.
* **Training protocol:** 300 episodes per run in full environment mode (`N_ESTIMATORS = 50`, `MAX_STEPS = 20`, `PATIENCE = 5`) with real XAI state blocks (SHAP and weak-region scores) enabled.
* **Validation-only selection & test isolation:** Training rewards and updates use validation Macro-F1 only. After training, `evaluate_dqn.py` runs the greedy policy (`explore=False`), selects the step with the highest validation Macro-F1, retrains the Random Forest classifier on that configuration, and evaluates **once** on the held-out test set.
* **Comparisons & ablation:**
  * **Baseline (No Aug):** Random Forest (`n_estimators=50`) trained on the original training split with all features.
  * **Random Masked:** `RandomMaskedLearner` for both agents on the exact same splits, seeds (`42, 43, 44`), and 300-episode budget.
  * **Vanilla DQN ablation:** Standard single-estimator DQN (`--vanilla-dqn`) evaluated on seed `42` for both datasets in `results/dqn_vanilla/`.

## 4. Results

### 4.1 Held-out test performance (mean ± std over seeds 42–44)

| Dataset | Metric | Double DQN | Baseline (No Aug) | Random Masked |
|---|---|---|---|---|
| WDBC | Macro-F1 | **0.9751 ± 0.0216** | 0.9581 ± 0.0196 | 0.9581 ± 0.0196 |
| WDBC | Balanced accuracy | **0.9751 ± 0.0218** | 0.9543 ± 0.0226 | 0.9543 ± 0.0226 |
| WDBC | G-mean | **0.9750 ± 0.0219** | 0.9536 ± 0.0233 | 0.9536 ± 0.0233 |
| WDBC | AUC-PR | 0.9884 ± 0.0156 | 0.9886 ± 0.0144 | **0.9889 ± 0.0148** |
| Diabetes | Macro-F1 | **0.7101 ± 0.0338** | 0.6969 ± 0.0307 | 0.6846 ± 0.0215 |
| Diabetes | Balanced accuracy | **0.7046 ± 0.0341** | 0.6891 ± 0.0289 | 0.6769 ± 0.0194 |
| Diabetes | G-mean | **0.6910 ± 0.0387** | 0.6679 ± 0.0313 | 0.6522 ± 0.0183 |
| Diabetes | AUC-PR | 0.6792 ± 0.0430 | **0.6922 ± 0.0596** | 0.6916 ± 0.0621 |

Per-seed test Macro-F1 outcomes:
* **WDBC:** Double DQN reaches `1.0000` (seed 42, vs. `0.9748` baseline), `0.9629` (seed 43, tied with `0.9629`), and `0.9624` (seed 44, vs. `0.9365` baseline) — **2 wins, 1 tie, 0 losses** against both Baseline and Random (`+0.0171` mean difference).
* **Diabetes:** Double DQN reaches `0.7489` (seed 42, vs. `0.7057` baseline / `0.6854` random), `0.6946` (seed 43, vs. `0.7222` / `0.7057`), and `0.6869` (seed 44, vs. `0.6627` / `0.6627`) — **2 wins, 0 ties, 1 loss** against Baseline (`+0.0133`) and Random (`+0.0255`).

![DQN held-out test comparison](figures/dqn_test_comparison.png)

### 4.2 Evidence of learning during training

Comparing the average cumulative shared reward of the first 10% of episodes (episodes 0–29) with the last 10% (episodes 270–299):

| Dataset | Policy | First 10% Return | Last 10% Return | Improvement |
|---|---|---|---|---|
| WDBC | Double DQN | -0.0122 | -0.0101 | **+0.0021** |
| WDBC | Random Masked | -0.0138 | -0.0132 | +0.0006 |
| Diabetes | Double DQN | -0.0824 | -0.0330 | **+0.0495** |
| Diabetes | Random Masked | -0.0783 | -0.0758 | +0.0025 |

On Diabetes, Double DQN increases average episode return by `+0.0495` (improving in all 3 seeds: `-0.0878 -> -0.0304`, `-0.0775 -> -0.0291`, `-0.0820 -> -0.0395`), whereas the random masked baseline remains essentially flat (`+0.0025`).

![DQN training learning curves](figures/curve_dqn_learning.png)

### 4.3 Behaviour of the trained agents

| Dataset | Policy | Selected features | Synthetic samples | Avg. episode length | Avg. train time |
|---|---|---|---|---|---|
| WDBC | Double DQN | 28.0 / 30 | 50.7 | 7.78 | 873.5 s (14.6 min) |
| Diabetes | Double DQN | 6.7 / 8 | 87.7 | 7.66 | 1,016.8 s (16.9 min) |

Across training transitions logged in `results/dqn/logs/*.jsonl`:
* **WDBC (7,006 steps):** 5,519 feature drops, 1,308 restores, 179 no-ops; augmentation choices show a clear learned preference for `ADASYN` (2,112) over `ROS` (1,287), `Gaussian` (1,147), `SMOTE` (1,099), and `noop` (1,361). In greedy test configurations, DQN reduced features to 29/30 (102 samples) on seed 42 and 25/30 (50 samples) on seed 44.
* **Diabetes (6,891 steps):** 4,249 feature drops, 1,945 restores, 697 no-ops; augmentation actions are spread across `ROS` (1,422), `ADASYN` (1,381), `Gaussian` (1,375), `SMOTE` (1,345), and `noop` (1,368). On seed 42, the greedy policy compacted the feature set to 5/8 features with 163 synthetic samples and improved test Macro-F1 from `0.7057` to `0.7489`.

### 4.4 Training diagnostics & Vanilla DQN ablation (Seed 42)

| Dataset | Variant | Val Macro-F1 | Test Macro-F1 | Selected features | Synthetic samples |
|---|---|---|---|---|---|
| WDBC | Double DQN (default) | 0.9749 | **1.0000** | 29 / 30 | 102 |
| WDBC | Vanilla DQN (`--vanilla-dqn`) | **0.9874** | 0.9875 | 29 / 30 | 87 |
| Diabetes | Double DQN (default) | 0.7579 | **0.7489** | 5 / 8 | 163 |
| Diabetes | Vanilla DQN (`--vanilla-dqn`) | **0.7618** | 0.7057 | 8 / 8 | 9 |

On seed 42, Vanilla DQN achieves slightly higher validation Macro-F1 during the greedy rollout (`0.9874` vs. `0.9749` on WDBC; `0.7618` vs. `0.7579` on Diabetes), while Double DQN generalizes better on the held-out test split on both datasets (`1.0000` vs. `0.9875` on WDBC; `0.7489` vs. `0.7057` on Diabetes) and produces slightly lower Q-value overestimation.

![DQN diagnostics and Double vs Vanilla ablation](figures/dqn_diagnostics_and_ablation.png)

## 5. Limitations

* **Three-seed sample size:** With $n = 3$ seeds (`42, 43, 44`), paired Wilcoxon signed-rank tests have minimum achievable two-sided p-value $0.25$ and cannot establish statistical significance ($p = 0.50$ on WDBC, $p = 0.75$ / $0.50$ on Diabetes). Expanding to 10 seeds (`42–51`) as in the PPO sweep is straightforward via `--seeds`.
* **Small test splits & validation-test gap:** On Diabetes (`N_test = 116`), a few changed predictions shift Macro-F1 noticeably, and choosing the best step on validation creates a small optimistic gap (mean val Macro-F1 `0.7649` vs. test `0.7101`).
* **Non-stationarity from independent learners:** Each agent treats the other agent's changing exploration policy as part of the environment, which slows Q-value stabilization during early exploration before $\varepsilon$ reaches its 0.05 floor.

## 6. Conclusion

DQN with Q-networks, target networks, experience replay, $\varepsilon$-greedy exploration, and strict action masking was implemented and validated via 11 unit/integration tests and full-mode 300-episode experiments across `wdbc` and `diabetes`. Both agents demonstrate clear reward learning over the random-masked floor (`+0.0495` vs. `+0.0025` on Diabetes) and improve mean held-out test Macro-F1, Balanced Accuracy, and G-mean over both the no-augmentation baseline and the random policy on both datasets while reducing average feature counts (`28.0/30` on WDBC, `6.7/8` on Diabetes).
