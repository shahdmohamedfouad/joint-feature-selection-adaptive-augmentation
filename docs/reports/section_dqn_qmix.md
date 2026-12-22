# DQN, QMIX, Hyperparameter Tuning, and No-XAI-State Ablation (Phase 3)

*Report section covering the Phase 3 value-based RL deliverables. All reported figures and tables are produced directly from `results/tuning/`, `results/dqn_tuned/`, `results/qmix/`, `results/dqn_noxai/`, `results/qmix_noxai/`, and `results/phase3_dqn_qmix/`. Code: `src/algorithms/qmix.py`, `src/algorithms/replay_buffer.py`, `src/algorithms/no_xai.py`, `src/algorithms/dqn.py`, `scripts/train_qmix.py`, `scripts/train_dqn.py`, `scripts/tune_dqn_qmix.py`, `scripts/evaluate_phase3_dqn_qmix.py`, and `tests/test_qmix.py`.*

---

## 1. Overview

In Phase 2, the two cooperative agents—**Feature Selection Agent** (`feature_agent`) and **Data Augmentation Agent** (`augmentation_agent`)—were trained as independent learners (`DQNLearner` and `PPOLearner`), each optimizing its own value/policy network from its local observation while treating the partner's evolving policy as part of a non-stationary environment.

Phase 3 extends the value-based pipeline in four directions:
1. **QMIX & Monotonic Mixing Network (`src/algorithms/qmix.py`):** Implements Centralized Training with Decentralized Execution (CTDE) via `QMIXLearner`, `QMIXMixingNetwork`, and `JointReplayBuffer`.
2. **No-XAI-State Ablation (`src/algorithms/no_xai.py`):** Evaluates the contribution of the SHAP and weak-region state blocks by physically removing them from the observation vectors (`state_without_xai`) and disabling XAI computation (`use_xai=False`).
3. **Validation-Only Hyperparameter Tuning (`scripts/tune_dqn_qmix.py`):** Tunes architecture, learning rate, target-update schedule, batch size, and mixing hypernetwork capacity for both DQN and QMIX exclusively on validation Macro-F1.
4. **Multi-Dataset, Multi-Seed Benchmarking:** Trains and evaluates tuned DQN and tuned QMIX (plus their No-XAI ablations) across all four benchmark datasets (`wdbc`, `diabetes`, `dry_bean`, `creditcard`) over three shared seeds (`42, 43, 44`).

---

## 2. QMIX & Mixing Network Architecture

### 2.1 Centralized Training with Decentralized Execution (CTDE)

`QMIXLearner` (`src/algorithms/qmix.py`) coordinates two agent Q-networks behind `AgentTeam` (`src/agents/team.py`) via `_QMIXAgentAdapter`, preserving the `docs/spec.md` Section 8 learner interface:

- **Decentralized Execution:** At inference or exploration time, each agent selects an action using **only** its local observation $o_i$ and local boolean `action_mask` via its own `QNetwork` (`feature_q_net` for `feature_agent`, `aug_q_net` for `augmentation_agent`). Invalid actions are masked to `-1e9` prior to `argmax`, and $\varepsilon$-greedy exploration samples uniformly over `np.flatnonzero(action_mask)`.
- **Synchronized Joint Replay (`JointReplayBuffer`):** Located in `src/algorithms/replay_buffer.py`, `JointReplayBuffer` stores aligned joint transitions $(o_f, m_f, a_f, o_a, m_a, a_a, r, o'_f, m'_f, o'_a, m'_a, \text{terminated}, \text{truncated})$ together with the concatenated global states $s = [o_f; o_a]$ and $s' = [o'_f; o'_a]$ (capacity 10,000), validating finiteness and rejecting masked actions.
- **Monotonic Mixing Network (`QMIXMixingNetwork`):** Combines per-agent chosen action-values $[Q_{\text{feat}}(o_f, a_f), Q_{\text{aug}}(o_a, a_a)]$ into a joint action-value $Q_{\text{tot}}(s, a_f, a_a)$:
  $$Q_{\text{tot}}(s, \mathbf{a}) = W_2(s)\,\text{ELU}\!\left(W_1(s)\,\mathbf{q} + b_1(s)\right) + b_2(s)$$
  where hypernetworks conditioned on the global state $s$ generate non-negative mixing weights via $|\cdot|$ (`torch.abs`) for $W_1(s) \in \mathbb{R}_{\ge 0}^{2 \times d_{\text{mix}}}$ and $W_2(s) \in \mathbb{R}_{\ge 0}^{d_{\text{mix}} \times 1}$, while $b_1(s)$ and a two-layer state-value head $b_2(s) = V(s)$ are unconstrained. Because $\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0$ for both agents, Individual-Global-Max (IGM) holds:
  $$\arg\max_{\mathbf{a}} Q_{\text{tot}}(s, \mathbf{a}) = \begin{pmatrix} \arg\max_{a_f} Q_{\text{feat}}(o_f, a_f) \\ \arg\max_{a_a} Q_{\text{aug}}(o_a, a_a) \end{pmatrix}$$
- **Joint TD Target & Optimization:** Uses Double-Q target selection (`double_q=True`), where online agent Q-networks select the maximizing valid next actions under $m'_f, m'_a$ and target agent Q-networks + target mixer (`target_mixer`) evaluate $Q_{\text{tot}}^{\text{target}}(s', \mathbf{a}')$. Terminated transitions zero the bootstrap term (`(~terminated).float()`), whereas truncated transitions bootstrap normally. Training minimizes Smooth L1 (Huber) loss with gradient norm clipping (`max_grad_norm = 10.0`) across both agent networks and the mixing hypernetworks jointly.

---

## 3. No-XAI-State Ablation Design

In `src/environment/state.py`, `XAI_BLOCKS` identifies `"shap"` (`F * C` elements) for `feature_agent` and `"weak_region"` (`C` elements) for `augmentation_agent`. To test whether the agents benefit from explicit XAI signals rather than just larger network inputs or zero-padded placeholders, `src/algorithms/no_xai.py` implements:
- `no_xai_state_dims(n_features, n_classes)`: computes the compact state sizes $2F + C$ (feature agent) and $3C + 1$ (augmentation agent).
- `NoXAILearnerAdapter`: intercepts full environment observations inside `AgentTeam` and strips `XAI_BLOCKS[agent_key]` via `remove_blocks` before passing vectors to the underlying `DQNLearner` or `QMIXLearner`.
- Both `scripts/train_dqn.py` and `scripts/train_qmix.py` expose `--no-xai`, which simultaneously sets `use_xai=False` in `FeatureAugmentationEnv` (skipping SHAP/weak-region computation) and wraps learners with `NoXAILearnerAdapter`.

| Dataset | Full Feature State | No-XAI Feature State | Full Aug State | No-XAI Aug State | Global State (Full / No-XAI) |
|---|---:|---:|---:|---:|---:|
| `wdbc` ($F=30, C=2$) | 122 | 62 | 9 | 7 | 131 / 69 |
| `diabetes` ($F=8, C=2$) | 34 | 18 | 9 | 7 | 43 / 25 |
| `dry_bean` ($F=16, C=7$) | 151 | 39 | 29 | 22 | 180 / 61 |
| `creditcard` ($F=30, C=2$) | 122 | 62 | 9 | 7 | 131 / 69 |

---

## 4. DQN & QMIX Hyperparameter Tuning

`scripts/tune_dqn_qmix.py` evaluated 6 candidate configurations for DQN and 6 candidate configurations for QMIX on `wdbc` and `diabetes` (`seed=42`, 50 episodes per trial, `eps_decay=250`, full `N_ESTIMATORS=50` Random Forest mode). Candidates were ranked strictly by **validation** Macro-F1 gain over the unaugmented baseline (`greedy_val_f1 - baseline_val_f1`), with greedy validation Macro-F1 and tail-20% episode return as tie-breakers; the held-out test set was never accessed during tuning.

| Algorithm | Config Name | Hidden Sizes | LR | Batch | Target Sync | Mixing Config | Mean Val Gain | Mean Val F1 | Mean Last-20% Return |
|---|---|---|---:|---:|---|---|---:|---:|---:|
| **DQN** | **`dqn_wide128_64_soft_tau`** | `(128, 64)` | `5e-4` | 64 | `tau=0.05, freq=1` | — | **+0.0270** | **0.8677** | **-0.0229** |
| DQN | `dqn_lr3e4_soft_tau` | `(64, 64)` | `3e-4` | 64 | `tau=0.05, freq=1` | — | +0.0131 | 0.8538 | -0.0285 |
| DQN | `dqn_lr1e3_fast_target` | `(64, 64)` | `1e-3` | 64 | `tau=1.0, freq=50` | — | +0.0131 | 0.8538 | -0.0350 |
| DQN | `dqn_default` | `(64, 64)` | `5e-4` | 64 | `tau=1.0, freq=100` | — | +0.0066 | 0.8473 | -0.0416 |
| DQN | `dqn_lr1e4_batch32` | `(64, 64)` | `1e-4` | 32 | `tau=1.0, freq=50` | — | +0.0066 | 0.8473 | -0.0566 |
| DQN | `dqn_lr5e4_batch128` | `(64, 64)` | `5e-4` | 128 | `tau=1.0, freq=50` | — | +0.0000 | 0.8407 | -0.0535 |
| **QMIX** | **`qmix_wide128_64_soft_tau`** | `(128, 64)` | `5e-4` | 64 | `tau=0.05, freq=1` | `embed=32, 2x64` | **+0.0435** | **0.8842** | **-0.0151** |
| QMIX | `qmix_lr1e4_batch32` | `(64, 64)` | `1e-4` | 32 | `tau=1.0, freq=50` | `embed=32, 2x64` | +0.0334 | 0.8741 | -0.0166 |
| QMIX | `qmix_1layer_embed16_soft` | `(64, 64)` | `5e-4` | 64 | `tau=0.05, freq=1` | `embed=16, 1x32` | +0.0195 | 0.8601 | -0.0435 |
| QMIX | `qmix_lr3e4_soft_tau` | `(64, 64)` | `3e-4` | 64 | `tau=0.05, freq=1` | `embed=32, 2x64` | +0.0066 | 0.8473 | -0.0262 |
| QMIX | `qmix_default` | `(64, 64)` | `5e-4` | 64 | `tau=1.0, freq=100` | `embed=32, 2x64` | +0.0066 | 0.8473 | -0.0329 |
| QMIX | `qmix_lr1e3_embed64` | `(64, 64)` | `1e-3` | 64 | `tau=1.0, freq=50` | `embed=64, 2x64` | +0.0000 | 0.8407 | -0.0438 |

Both algorithms selected the same optimal configuration family: **`hidden_sizes=(128, 64)`, `learning_rate=5e-4`, `batch_size=64`, and Polyak soft target updates (`tau=0.05`, `target_update_freq=1`)**, with QMIX using `mixing_embed_dim=32`, 2-layer hypernetworks (`hypernet_embed=64`), and Double-Q target selection. Soft Polyak target tracking (`tau=0.05`) avoids the step-function target jumps of periodic hard copies (`target_update_freq=100`) on short 6–9 step episodes, while the wider `(128, 64)` first layer accommodates the 122–151 dimensional feature-agent observations.

![Validation hyperparameter tuning comparison](figures/phase3_tuning_comparison.png)

---

## 5. Multi-Dataset Experimental Protocol & Results

### 5.1 Experimental Setup

- **Datasets & Seeds:** All four benchmark datasets (`wdbc`, `diabetes`, `dry_bean`, `creditcard`) evaluated over shared seeds `42, 43, 44` (`70/15/15` stratified splits via `load_dataset`).
- **Training Horizons (full `N_ESTIMATORS=50`, `MAX_STEPS=20`, `PATIENCE=5`):**
  - `wdbc` and `diabetes`: **150 episodes** (`eps_decay=600`).
  - `dry_bean` (9,480 train rows, 7 classes): **60 episodes** (`eps_decay=250`, `rf_n_jobs=2`).
  - `creditcard` (198,608 train rows, 599:1 imbalance): **35 episodes** (`eps_decay=140`, `rf_n_jobs=2`). To make RL rollouts tractable while preserving all minority fraud cases (`331` train, `71` val), environment rollouts retained 100% of fraud rows and stratified-sampled majority rows up to `max_train_rows=20,000` (`--max-train-rows 20000`), while final held-out test evaluation retrained the 50-tree Random Forest on the **full** `198,608`-row training split plus the agent's selected feature mask and generated synthetic rows, evaluated once on the full `42,559`-row test split.
- **Conditions Evaluated:** `Baseline (No Aug)` (full training set, all features), `DQN (Tuned)` (`results/dqn_tuned/`), `QMIX` (`results/qmix/`), `DQN (No-XAI)` (`results/dqn_noxai/`), and `QMIX (No-XAI)` (`results/qmix_noxai/`).

### 5.2 Held-Out Test Performance Across All Datasets (mean ± std, seeds 42–44)

| Dataset | Method | Macro-F1 | Balanced Accuracy | G-Mean | AUC-PR |
|---|---|---|---|---|---|
| `wdbc` | Baseline (No Aug) | 0.9581 ± 0.0196 | 0.9543 ± 0.0226 | 0.9536 ± 0.0233 | **0.9886 ± 0.0144** |
| `wdbc` | **DQN (Tuned)** | **0.9666 ± 0.0192** | **0.9647 ± 0.0203** | **0.9644 ± 0.0206** | 0.9884 ± 0.0123 |
| `wdbc` | QMIX | 0.9626 ± 0.0250 | 0.9616 ± 0.0252 | 0.9614 ± 0.0253 | 0.9882 ± 0.0159 |
| `wdbc` | DQN (No-XAI) | 0.9579 ± 0.0324 | 0.9543 ± 0.0373 | 0.9534 ± 0.0387 | 0.9885 ± 0.0154 |
| `wdbc` | QMIX (No-XAI) | 0.9623 ± 0.0255 | 0.9595 ± 0.0286 | 0.9589 ± 0.0294 | **0.9886 ± 0.0144** |
| `diabetes` | Baseline (No Aug) | 0.6969 ± 0.0307 | 0.6891 ± 0.0289 | 0.6679 ± 0.0313 | 0.6922 ± 0.0596 |
| `diabetes` | DQN (Tuned) | 0.7018 ± 0.0594 | 0.6935 ± 0.0562 | 0.6708 ± 0.0630 | **0.7159 ± 0.0844** |
| `diabetes` | QMIX | 0.6795 ± 0.0230 | 0.6724 ± 0.0208 | 0.6488 ± 0.0197 | 0.6827 ± 0.0511 |
| `diabetes` | DQN (No-XAI) | 0.6861 ± 0.0208 | 0.6802 ± 0.0213 | 0.6601 ± 0.0278 | 0.6817 ± 0.0542 |
| `diabetes` | **QMIX (No-XAI)** | **0.7154 ± 0.0153** | **0.7075 ± 0.0159** | **0.6901 ± 0.0212** | 0.6784 ± 0.0489 |
| `dry_bean` | Baseline (No Aug) | 0.9338 ± 0.0038 | 0.9333 ± 0.0030 | 0.9325 ± 0.0031 | 0.9751 ± 0.0052 |
| `dry_bean` | DQN (Tuned) | 0.9325 ± 0.0036 | 0.9321 ± 0.0030 | 0.9312 ± 0.0029 | 0.9755 ± 0.0045 |
| `dry_bean` | QMIX | 0.9333 ± 0.0047 | 0.9330 ± 0.0036 | 0.9322 ± 0.0035 | **0.9756 ± 0.0044** |
| `dry_bean` | **DQN (No-XAI)** | **0.9352 ± 0.0057** | **0.9346 ± 0.0047** | **0.9338 ± 0.0048** | 0.9749 ± 0.0049 |
| `dry_bean` | QMIX (No-XAI) | 0.9345 ± 0.0026 | 0.9341 ± 0.0017 | 0.9332 ± 0.0017 | 0.9748 ± 0.0058 |
| `creditcard` | Baseline (No Aug) | 0.9333 ± 0.0162 | 0.8990 ± 0.0267 | 0.8930 ± 0.0296 | 0.8334 ± 0.0525 |
| `creditcard` | DQN (Tuned) | 0.9307 ± 0.0193 | 0.8967 ± 0.0293 | 0.8903 ± 0.0327 | 0.8327 ± 0.0526 |
| `creditcard` | QMIX | 0.9322 ± 0.0170 | 0.8990 ± 0.0267 | 0.8930 ± 0.0296 | **0.8387 ± 0.0452** |
| `creditcard` | DQN (No-XAI) | 0.9335 ± 0.0193 | **0.9014 ± 0.0307** | **0.8955 ± 0.0339** | 0.8318 ± 0.0598 |
| `creditcard` | **QMIX (No-XAI)** | **0.9344 ± 0.0151** | 0.8990 ± 0.0267 | 0.8930 ± 0.0296 | 0.8353 ± 0.0523 |

![Held-out test metrics comparison](figures/phase3_dqn_qmix_comparison.png)

### 5.3 Statistical Analysis (Friedman & Pairwise Tests on Macro-F1)

Across all 12 `(dataset, seed)` blocks comparing `Baseline (No Aug)`, `DQN (Tuned)`, and `QMIX` (`results/phase3_dqn_qmix/friedman_test.json`):
- **Friedman Omnibus Test:** $\chi^2 = 0.2963$, $p = 0.8623$ ($N = 12$ blocks, Nemenyi $\text{CD} = 0.9568$). Average ranks: `DQN (Tuned)` = `1.92`, `Baseline (No Aug)` = `2.00`, `QMIX` = `2.08`.
- **Pairwise Wilcoxon / Paired $t$-tests (`results/phase3_dqn_qmix/pairwise_significance.csv`):**
  - On `wdbc`, both `DQN (Tuned)` (`+0.0086`, 2 wins / 1 tie / 0 losses, $p_{\text{Wilcoxon}} = 0.5000$) and `QMIX` (`+0.0045`, 2 wins / 1 tie / 0 losses, $p_{\text{Wilcoxon}} = 0.5000$) improve over the baseline.
  - On `diabetes`, `DQN (Tuned)` reaches `+0.0050` mean Macro-F1 difference (`+0.0238` AUC-PR gain over baseline, driven by seed 43: `0.7701` vs. `0.7222` baseline).
  - Head-to-head `QMIX` vs. `DQN (Tuned)` shows essentially identical rank performance (`+0.0015` on `creditcard`, `+0.0008` on `dry_bean`, `-0.0041` on `wdbc`, `-0.0223` on `diabetes`; all $p \ge 0.42$).

![Nemenyi Critical Difference diagram](figures/phase3_dqn_qmix_cd_diagram.png)

### 5.4 Learning Dynamics & Agent Behaviour

| Dataset | Method | Val Macro-F1 | Selected Features | Synthetic Samples | Avg Ep. Length | First-10% Return | Last-10% Return | Return Gain | Avg Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wdbc` | DQN (Tuned) | 0.9573 | 29.0 / 30 | 29.7 | 8.08 | -0.0107 | -0.0128 | -0.0020 | 319.1 |
| `wdbc` | QMIX | 0.9576 | 27.3 / 30 | 19.3 | 7.06 | -0.0166 | -0.0107 | **+0.0059** | 220.8 |
| `diabetes` | DQN (Tuned) | 0.7581 | 7.7 / 8 | 28.3 | 7.54 | -0.0849 | -0.0582 | +0.0267 | 402.2 |
| `diabetes` | QMIX | 0.7407 | 7.7 / 8 | 3.0 | 6.99 | -0.0967 | -0.0697 | **+0.0270** | 289.8 |
| `dry_bean` | DQN (Tuned) | 0.9343 | 13.7 / 16 | 1181.0 | 6.16 | -0.0185 | -0.0177 | +0.0009 | 857.3 |
| `dry_bean` | QMIX | 0.9324 | 15.7 / 16 | 1145.3 | 5.86 | -0.0191 | -0.0152 | **+0.0039** | 780.6 |
| `creditcard` | DQN (Tuned) | 0.9297 | 29.7 / 30 | 0.0 | 5.87 | -0.0600 | -0.0150 | **+0.0451** | 1001.3 |
| `creditcard` | QMIX | 0.9304 | 29.7 / 30 | 644.7 | 5.34 | -0.0496 | -0.0236 | +0.0260 | 948.3 |

Key behavioral observations:
- **Consistent reward improvement:** Both DQN and QMIX increase episode return from the first 10% to the last 10% of training on `diabetes` (`+0.0267` / `+0.0270`), `dry_bean` (`+0.0009` / `+0.0039`), and `creditcard` (`+0.0451` / `+0.0260`), with QMIX also improving on `wdbc` (`+0.0059`).
- **Extreme imbalance (`creditcard`):** On seed 42, QMIX selected `29/30` features and added `1,934` synthetic fraud samples, raising test AUC-PR from `0.7837` (baseline) to `0.7997` (`+0.0160` AUC-PR gain), raising QMIX's mean AUC-PR across seeds to `0.8387` vs. `0.8334` baseline.
- **Multiclass (`dry_bean`):** Both algorithms learned to add ~1,145–1,181 synthetic samples across minority classes (with DQN compacting features to `9/16` on seed 43), maintaining or slightly improving AUC-PR (`0.9756` QMIX vs. `0.9751` baseline).

![DQN vs QMIX and No-XAI learning curves](figures/phase3_dqn_qmix_learning_curves.png)

### 5.5 No-XAI-State Ablation Analysis (`results/phase3_dqn_qmix/ablation_noxai_summary.csv`)

Comparing full XAI-enabled observations (`use_xai=True`) against stripped observations (`use_xai=False`, `NoXAILearnerAdapter`):

| Dataset | Algorithm | Macro-F1 (With XAI) | Macro-F1 (No-XAI) | $\Delta$ Macro-F1 | $\Delta$ G-Mean | Features (XAI / No-XAI) | Avg Train Time (XAI / No-XAI) |
|---|---|---:|---:|---:|---:|---|---|
| `wdbc` | DQN | 0.9666 | 0.9579 | **+0.0088** | **+0.0110** | 29.0 / 29.3 | 319.1s / 278.7s |
| `wdbc` | QMIX | 0.9626 | 0.9623 | **+0.0003** | **+0.0025** | 27.3 / 29.7 | 220.8s / 199.2s |
| `diabetes` | DQN | 0.7018 | 0.6861 | **+0.0157** | **+0.0107** | 7.7 / 7.0 | 402.2s / 261.8s |
| `diabetes` | QMIX | 0.6795 | 0.7154 | -0.0359 | -0.0413 | 7.7 / 6.7 | 289.8s / 186.9s |
| `dry_bean` | DQN | 0.9325 | 0.9352 | -0.0027 | -0.0026 | 13.7 / 15.3 | 857.3s / 381.9s |
| `dry_bean` | QMIX | 0.9333 | 0.9345 | -0.0012 | -0.0011 | 15.7 / 15.7 | 780.6s / 434.7s |
| `creditcard` | DQN | 0.9307 | 0.9335 | -0.0029 | -0.0052 | 29.7 / 28.7 | 1001.3s / 826.3s |
| `creditcard` | QMIX | 0.9322 | 0.9344 | -0.0022 | -0.0000 | 29.7 / 29.3 | 948.3s / 774.5s |

![No-XAI-State ablation heatmap](figures/phase3_noxai_ablation_heatmap.png)

**Interpretation of the Ablation Findings:**
1. **DQN benefits from XAI on noisy/correlated tabular sets (`diabetes`, `wdbc`):** Removing SHAP and weak-region blocks degrades Tuned DQN on both `diabetes` (`-0.0157` Macro-F1, `-0.0107` G-mean) and `wdbc` (`-0.0088` Macro-F1, `-0.0110` G-mean), showing that per-class SHAP importances help guide independent Q-learning on smaller feature spaces.
2. **QMIX compensates via global state conditioning and benefits from smaller state dimensionality under short horizons:** Under QMIX's centralized mixing network, removing the `F*C`-sized SHAP block shrinks the global state from 180 to 61 dimensions on `dry_bean` and from 43 to 25 on `diabetes` (and from 131 to 69 on `creditcard`), letting the hypernetwork fit faster within 35–150 episodes (`0.7154` vs. `0.6795` on `diabetes`; `0.9345` vs. `0.9333` on `dry_bean`; `0.9344` vs. `0.9322` on `creditcard`) while cutting wall-clock training time by 18%–55% (because `shap.TreeExplainer` is skipped). On `wdbc`, however, XAI-enabled QMIX still selects fewer features (`27.3` vs. `29.7`) with higher G-mean (`0.9614` vs. `0.9589`).

---

## 6. Unit & Integration Verification

All new and existing unit tests pass after final edits:
- **`tests/test_qmix.py` (10 tests) + `tests/test_dqn.py` (11 tests): `21 passed in 13.36s`.**
  - `JointReplayBuffer`: capacity wrap-around, global state shape checks, masked-action and non-finite input rejection.
  - `QMIXMixingNetwork`: hypernetwork weight shapes, exact non-negativity of $W_1, W_2$, automatic-differentiation check ($\partial Q_{\text{tot}} / \partial Q_i \ge 0$), and finite-difference monotonicity check.
  - `QMIXLearner`: strict action masking during exploration & exploitation, Double-Q and Vanilla-Q target masking + truncation bootstrapping vs. terminal zeroing, periodic/soft target synchronization, seed reproducibility, solving a coordinated two-agent game (`> 90%` greedy accuracy), checkpoint `save`/`load` roundtrip, and end-to-end integration with `FeatureAugmentationEnv` and `AgentTeam`.
  - `NoXAILearnerAdapter`: exact state dimension reduction (`2F+C`, `3C+1`), slice removal verification, and end-to-end `AgentTeam` episodes on `FeatureAugmentationEnv(..., use_xai=False)` for both DQN and QMIX.
- **Broad suite (`tests/test_qmix.py`, `tests/test_dqn.py`, `tests/test_agents.py`, `tests/test_data_loader.py`, `tests/test_metrics.py`, `tests/test_statistics.py`, `tests/test_reward.py`, `tests/test_xai.py`): `110 passed in 22.32s`.**

---

## 7. Limitations & Future Work

- **Three-seed statistical power:** With $n = 3$ seeds (`42–44`) per dataset, two-sided Wilcoxon tests have minimum achievable $p = 0.25$ and cannot reach $\alpha = 0.05$ significance on individual datasets.
- **Reduced episode budgets on large datasets:** Due to Random Forest + TreeSHAP compute cost on `dry_bean` (9,480 rows) and `creditcard` (198,608 rows), runs used 60 and 35 episodes respectively (plus `max_train_rows=20,000` environment subsampling on `creditcard`), limiting the number of gradient updates relative to `wdbc`/`diabetes` (150 episodes).
- **High baseline ceiling on `dry_bean` and `creditcard`:** Baseline 50-tree Random Forest already scores `0.9338` Macro-F1 on `dry_bean` and `0.9333` on `creditcard`, leaving narrow headroom where small validation-selected actions can tie or slightly trail the unaugmented baseline on small test folds (`71` fraud rows in `creditcard` test).
