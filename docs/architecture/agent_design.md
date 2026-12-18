# Agent Design (Phase 2)

Owner: Member 4. Code: `src/agents/`, `src/environment/action_space.py`, `src/environment/state.py`.
Example sizes below are for Breast Cancer (F = 30 features, C = 2 classes,
M = 4 methods, K = 3 amount ratios).

## 1. Cooperative setting

Two agents act **simultaneously** on one shared environment and receive **one shared reward**
(validation Macro-F1 based, defined by Member 5). Each agent has its own state, action space and
learner (independent learners for DQN and PPO). They are coupled through the environment: the
feature mask changes what the classifier sees, and the added samples change which features look useful.

## 2. Feature Selection Agent (`FeatureSelectionAgent`, key `feature_agent`)

**Role.** Optimise the feature subset: remove noise and redundant features while protecting minority-class performance.
**Local objective.** Higher macro-F1 / G-mean with fewer features.

**State** (size `2F + F*C + C` = 122)

| Block | Size | Example size | Meaning | Source |
|---|---|---|---|---|
| `mask` | F | 30 | 1 = feature kept, 0 = feature dropped | environment |
| `shap` | F x C | 60 | mean absolute SHAP value per feature and class, divided by the global maximum; 0 for dropped features | XAI module (Member 6) |
| `correlation` | F | 30 | mean absolute Pearson correlation with the other features (redundancy), from the original training data | environment |
| `class_f1` | C | 2 | validation F1 of each class | environment |

**Actions** (`F + 1` = 31): ID `i < F` toggles feature `i` (drop if kept, restore if
dropped); ID `F` = 30 is the No-op. **Mask:** dropping is invalid when only the minimum
number of features (`MIN_FEATURES`) would remain; restoring and No-op are always valid.

## 3. Augmentation Agent (`AugmentationAgent`, key `augmentation_agent`)

**Role.** Decide where (class), how (method) and how much (amount) to augment, based on where the model actually fails.
**Local objective.** Improve minority-class recall / F1 with the fewest, highest-quality synthetic samples.

**State** (size `4C + 1` = 9)

| Block | Size | Example size | Meaning | Source |
|---|---|---|---|---|
| `class_counts` | C | 2 | current class count / current training-set size | environment |
| `class_errors` | C | 2 | 1 - validation recall of each class | environment |
| `uncertainty` | C | 2 | mean (1 - max predicted probability) over the validation rows of each class | environment |
| `weak_region` | C | 2 | weak-region score of each class, in [0, 1] | XAI module (Member 6) |
| `budget_ratio` | 1 | 1 | remaining augmentation budget / initial budget | environment |

**Actions** (`C*M*K + 1` = 25):

```
action_id = class_index * M * K + method_index * K + amount_index
class_index, remainder = divmod(action_id, M * K)
method_index, amount_index = divmod(remainder, K)
```

Methods (fixed order): SMOTE, ADASYN, ROS, Gaussian. Amount ratios: [0.05, 0.1, 0.2].
The last ID (24) is the No-op and is checked **before** decoding.

Amounts: `class_budget[i] = majority_count - class_count[i]`; `nominal = max(1, ceil(total_budget * ratio))`;
`effective = min(nominal, remaining_budget, remaining_class_budget)`. Budgets are upper limits, not targets.

**Mask.** An action is invalid when its effective amount is 0 (class or total budget used up) or when the
method cannot run for that class (toolbox rule below). The No-op is always valid. Methods are never
substituted: an infeasible action is masked, and calling the toolbox directly raises an error.

| Method | Needs |
|---|---|
| ROS | at least 1 row in the class |
| SMOTE | at least 2 distinct rows in the class |
| Gaussian | at least 2 rows with some spread in the class |
| ADASYN | as SMOTE, plus at least one class row with a neighbour from another class |

## 4. Interface for learners (Members 2 and 3, spec section 8)

Agents wrap a learner object with these methods; optimisation stays inside the learner:

```python
select_action(state, action_mask, *, explore=True) -> int
observe(state, action_mask, action, reward, next_state, next_action_mask, terminated, truncated) -> None
end_episode() -> None
save(path) -> None
```

The agent checks every state (shape, finite, in [0, 1]), every mask (Boolean, right length, at least one
valid action) and every action the learner returns (integer, in range, **not masked**) and raises a clear
`ValueError` otherwise. Use masks in action selection **and** in target-Q / policy computation.
`terminated` and `truncated` are passed separately: bootstrap truncated transitions, not terminal ones.

## 5. Running the pair (`AgentTeam`)

```python
team = AgentTeam.from_env(env, feature_learner, augmentation_learner)
states, info = env.reset(seed=seed)
while not done:
    masks = info["action_masks"]
    actions = team.select_actions(states, masks)            # same snapshot
    next_states, reward, terminated, truncated, next_info = env.step(actions)
    team.observe(states, masks, actions, reward, next_states,
                 next_info["action_masks"], terminated, truncated)   # shared reward to both
    states, info = next_states, next_info
    done = terminated or truncated
team.end_episode()
```

`RandomMaskedLearner` (in `src/agents/policies.py`) is a mask-respecting random learner for testing.

## 6. Helpers for other members

* **Member 6 (XAI).** The SHAP block is `agent.state_layout["shap"]` and the weak-region block is
  `agent.state_layout["weak_region"]`. `team.describe_actions(actions, feature_mask_before=..., effective_amount=...)`
  returns JSON-ready dictionaries with a readable `text` for decision logs.
* **Member 2 (Phase 3, No-XAI-state ablation).** `agent.state_without_xai(state)` deletes the XAI blocks
  (shorter vector, `agent.state_dim_without_xai`); `agent.zero_xai(state)` zeroes them (same size).
  Both accept a single state or a batch.
* **Latent-space sampling (Phase 3).** Adding a fifth method makes `M = 5`, so the augmentation action
  count becomes `C*5*K + 1`. Sizes come from `config.AUGMENTATION_METHODS`, so agents resize automatically,
  but learners must be rebuilt.
