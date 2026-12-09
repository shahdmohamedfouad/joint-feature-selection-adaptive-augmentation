# Project Specification — Phase 2

**Project:** Joint Feature Selection and Adaptive Data Augmentation using Multi-Agent Reinforcement Learning and Explainable AI  


See [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) for the project rationale and [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) for component relationships. This document defines the technical integration contract and target behavior.

## 1. Data Contract

Datasets: Wisconsin Diagnostic Breast Cancer and Pima Indians Diabetes. The environment supports numerical binary or multiclass data with at least two features and two classes.

`load_dataset(name, seed) -> dict` returns `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test`, `feature_names`. X arrays are finite numerical matrices `(N, F)` with identical original feature order; y arrays are 1-D integer labels `0..C-1`, with all classes represented in each split. Feature names match the F columns.

Inspect missing/invalid values, duplicates and class imbalance; use stratified 70/15/15 train/validation/test splits. Fit imputation and scaling on training data only. Augment training data only. Validation is used for reward and model selection; held-out test data is reserved for final evaluation and never passed to the environment.

## 2. Environment API

Location: `src/environment/joint_environment.py`.

```python
FeatureAugmentationEnv(X_train, y_train, X_val, y_val, light_mode=False)
states, info = env.reset(seed=None, options=None)
next_states, reward, terminated, truncated, info = env.step(actions)
```

`states`, `actions` and `info["action_masks"]` are dictionaries with the exact keys `feature_agent` and `augmentation_agent`. Actions are integer IDs. Observations are finite `np.float32` vectors in `[0, 1]` (`spaces.Dict` of `spaces.Box`); actions use `spaces.Dict` of `spaces.Discrete`. Dimensions are dataset-specific and fixed during a run. Masks are 1-D Boolean arrays matching the action counts (`True` = valid).

Reset restores the original training data, all features, budgets, counters and episode flags, clears episode XAI caches in the integrated system, fits the baseline classifier and returns observations and masks. Each step validates both decisions against the same pre-step snapshot, prepares and validates samples, toggles the feature mask, appends samples, updates budgets, retrains the classifier, calculates reward, updates counters/flags and constructs the next observations and info. Invalid joint actions raise `ValueError` before data or mask mutation; step before reset or after episode completion raises `RuntimeError`.

Original training and validation arrays are protected from modification. Added rows accumulate only within an episode and retain all original columns. Apply the feature mask only to classifier inputs, including validation inputs. Refit Random Forest at every step using a fixed classifier seed within the run. Record validation Macro-F1 (equal class weights), per-class F1, predictions, class-aligned probabilities and fit time in seconds.

## 3. Observation Contract

F = original feature count; C = class count. Features use original column order; classes use ascending encoded order. Concatenate blocks in the exact order shown.

| Feature agent block | Size | Definition |
|---|---:|---|
| Feature mask | F | 1 selected, 0 excluded |
| SHAP | F*C | Mean absolute importance, matrix `(F,C)`, flattened in feature-major order; normalize by global maximum, zero if maximum is zero; excluded features must be zero in the integrated state |
| Correlation | F | Mean absolute Pearson correlation with all other original features, excluding self; computed on original training data; undefined correlations zero |
| Per-class F1 | C | Validation F1 in class order |

Dimension: `2*F + F*C + C`.

| Augmentation agent block | Size | Definition |
|---|---:|---|
| Class counts | C | Current class counts / current training size |
| Class errors | C | 1 minus validation recall per true class |
| Uncertainty | C | Mean `1 - max(predicted_probability)` per true validation class |
| Weak-region scores | C | Class-level weakness in `[0,1]` |
| Budget ratio | 1 | Remaining global budget / initial budget; zero if initial budget is zero |

Dimension: `4*C + 1`.

`build_states(env, shap_scores=None, weak_region_scores=None) -> dict` returns observations compatible with `env.observation_space`. Zero XAI inputs are permitted for component tests only. The integrated state must include real XAI values. Handle undefined values and zero denominators safely.

## 4. Actions, Budgets and Masks

**Feature agent:** `F+1` actions. IDs `0..F-1` toggle original features; `F` is No-op. Removal is masked if fewer than the configured minimum features would remain. Restoration and No-op are always allowed.

**Augmentation agent:** `C*M*K+1` actions, where M=4 methods in fixed order `[SMOTE, ADASYN, ROS, Gaussian]` and K=3 amount ratios `[0.05, 0.10, 0.20]`. Encoding and decoding:

```python
action_id = class_index * M * K + method_index * K + amount_index
class_index, remainder = divmod(action_id, M * K)
method_index, amount_index = divmod(remainder, K)
```

The final ID `C*M*K` is No-op; check it before decoding. Keep action slots fixed even if amounts coincide.

```python
class_budget[i] = majority_count - original_class_count[i]
total_budget = sum(class_budgets)
nominal_amount = max(1, ceil(total_budget * ratio)) if total_budget > 0 else 0
effective_amount = min(nominal_amount, remaining_budget, remaining_class_budget)
```

Budgets are upper limits, not mandatory balancing targets. Mask zero-effective-amount actions, unavailable methods and infeasible method-specific requests. Deduct actual added rows from global and class budgets; ROS duplicates count as added rows. No-op is always valid. When the global budget is exhausted, augmentation is limited to No-op but feature selection may continue.

### Augmentation toolbox

```python
can_augment(X_original, y_original, target_class, method, n) -> bool
augment(X_original, y_original, target_class, method, n, rng) -> tuple
```

`n` is effective count; `rng` is a NumPy Generator. Return only new rows `(X_added, y_added)` of shapes `(n,F)` and `(n,)`, finite values, original column order and target-class labels. Use original training rows as source, do not mutate them, check feasibility before enabling actions, and raise an explicit error rather than silently substituting methods or returning an unexpected count. Integration points: `_can_augment()` and `_generate_samples()`.

## 5. Reward Contract

Both agents receive the same finite scalar per step:

```python
reward = current_f1 - previous_f1 - feature_penalty - sample_penalty - redundancy_penalty - time_penalty
```

```python
calculate_reward(previous_f1, current_f1, selected_features, total_features,
                 synthetic_count, total_budget, redundancy_score, training_time) -> float
redundancy_fn(X_original, X_added_all) -> float
```

F1 values are validation Macro-F1; `synthetic_count` is cumulative added rows including ROS; `total_budget` is the initial global budget; `training_time` is current classifier fit time in seconds. Redundancy is a finite nonnegative statistic computed on training data only, zero when no samples are added. Document the final penalty definitions, scales and weights; handle zero denominators. Integration point: `_calculate_reward()`. Performance-delta reward is available for core tests, not final experiments.

## 6. Transition Information and Episode End

Both reset and step return these fields:

| Type | Keys |
|---|---|
| dict | `action_masks`, `component_status` |
| float | `initial_f1`, `previous_f1`, `macro_f1`, `best_f1`, `training_time`, `reward` |
| np.ndarray | `per_class_f1`, `feature_mask`, `class_remaining_budgets` |
| int | `step`, `selected_features`, `samples_added`, `synthetic_count`, `initial_budget`, `remaining_budget`, `no_improvement_steps` |
| bool | `terminated`, `truncated` |
| str or None | `termination_reason` |

Step also returns integer `feature_action`, `augmentation_action`, `nominal_amount`, `effective_amount`, plus `target_class` (int or None) and `augmentation_method` (str or None). For augmentation No-op, class/method are None and amounts and added count are zero. Arrays are independent snapshots. Aliases: `added_samples` = `samples_added`; `total_synthetic_samples` = `synthetic_count`.

The improvement reference starts at baseline F1 and is updated only when current F1 exceeds it by more than `MIN_IMPROVEMENT`; reset patience on such improvement, otherwise increment it. Track actual best F1 separately. `terminated=True` when patience is exhausted; `truncated=True` when the step limit is reached without termination. Termination takes priority if both conditions hold. Reasons: `no_improvement`, `max_steps`, or None. Budget exhaustion alone does not end the episode.

## 7. XAI Contract

```python
shap_fn(model, X_reference_selected, feature_mask, classes) -> np.ndarray
weak_region_fn(y_val, probabilities, classes) -> np.ndarray
```

SHAP returns `(F,C)` in original feature order with excluded features zero; references come from training data. Weak-region scores return `(C,)` within `[0,1]`; probability columns follow encoded class order. Refresh at reset, every three steps by default, and when the mask changes; clear caches on reset. Integration point: `_get_states()` calls `build_states` with XAI outputs.

LIME investigates individual misclassified predictions. Link SHAP/LIME evidence to recorded agent actions and their context; classifier explanations are not direct explanations of the RL policy. Preserve reproducible model references or snapshots where needed.

## 8. RL and Training Contract

Evaluate two independent DQN learners and two independent PPO learners in separate configurations. Each configuration has one feature agent and one augmentation agent, with separate networks and learning updates.

```python
select_action(state, action_mask, *, explore=True) -> int
observe(state, action_mask, action, reward, next_state,
        next_action_mask, terminated, truncated) -> None
end_episode() -> None
save(path) -> None
```

DQN uses Q-network, replay buffer, target network and epsilon-greedy exploration; apply masks in selection and target Q calculations. PPO uses actor-critic, rollout buffer, GAE and clipped objective; preserve masks, action log probabilities and value estimates for updates. Bootstrap truncated transitions from the final observation, not terminal transitions.

The shared loop initializes a new environment and two agents for each dataset/algorithm/seed, selects both actions from the same snapshot, executes a joint step, passes each agent its transition and the shared reward, logs the transition, advances observations and calls both `end_episode()` hooks when either flag is true. Optimization stays inside the adapters; save checkpoints and results. Count shared reward once per step in episode summaries.

## 9. Logging and Evaluation

Store one JSON object per transition in a run-specific `.jsonl` file under `logs/`. Include run ID, dataset, algorithm, seed, mode, episode and step, previous/next observations and masks, all transition info in Section 6, reward components when available, redundancy score and total step time. Convert NumPy values to JSON-compatible values and use null where appropriate. Save run configuration and reproducible model references. Save episode summaries (cumulative reward, length, final/best F1, selected features, added samples, elapsed time, termination reason), checkpoints and experiment outputs under `results/`.

Metrics: Macro-F1, balanced accuracy, G-mean, AUC-PR, cumulative shared reward, selected feature count, added sample count, classifier fit time and total execution time. Baselines: original dataset, ROS, SMOTE, ADASYN, mutual information feature selection, recursive feature elimination, and feature selection followed by augmentation. Document baseline settings. Compare DQN/PPO using consistent splits, seeds, classifier settings and augmentation constraints. Report learning curves, performance, feature reduction, budget utilization, runtime and explanations. Select model/feature configuration using validation only; use the held-out test set exclusively for final evaluation with the selected feature mask.

## 10. Configuration

Core settings in `configs/config.py`:

| Parameter | Full | Light |
|---|---:|---:|
| Random Forest trees | 50 | 10 |
| Max steps | 20 | 5 |
| Patience | 5 | 3 |
| Minimum features | 2 | 2 |
| Minimum improvement | 0.0001 | 0.0001 |
| Default seed | 42 | 42 |

Experiment seeds: 42, 43, 44. XAI refresh: 3 steps by default. Light mode is for fast tests/demos; final comparisons use consistent full-mode settings. Other data and augmentation settings are defined in Sections 1 and 4.

## 11. Acceptance and Component Status

Run `python -m tests.test_environment` to verify initialization, input validation, dimensions, decoding, masks, budgets and rounding, reset/step, classifier training, observation compatibility, data protection, independent info snapshots, feature restoration, invalid actions, termination priority, light mode and balanced data.

The current core supports ROS, performance-delta reward and preliminary observations for component testing. The full toolbox, final reward, completed state construction, real XAI, DQN/PPO, shared training, logging and evaluation must be integrated and tested before final experiments. Record component status; do not present development results as final experimental evidence. Maintain the shared interfaces and feature/class/action ordering across all modules.
