# Agent Design (Member 4)

*Section for the Phase 2 report. Sizes in examples are for Breast Cancer: F = 30 features, C = 2 classes,
M = 4 augmentation methods, K = 3 amount ratios. Full technical details: `docs/architecture/agent_design.md`.*

## 1. Overview

The system is a cooperative Markov game with two agents that act at the same time on one shared environment and
receive one shared reward. The **Feature Selection Agent** decides which features the classifier may use. The
**Augmentation Agent** decides where, how and how much synthetic data to add to the training set. The agents are
coupled through the environment: the feature mask changes what the classifier sees, and the added samples change
which features look useful. Each agent has its own state, action space and learner; the learning algorithms (DQN and
PPO) are implemented by other team members behind a common interface.

| | Feature Selection Agent | Augmentation Agent |
|---|---|---|
| Role | Optimise the feature subset, removing noise and redundancy while protecting minority classes | Decide where, how and how much to augment, based on where the model fails |
| Local objective | Higher macro-F1 and G-mean with fewer features | Better minority-class recall and F1 with the fewest, highest-quality synthetic samples |
| State size | 2F + F*C + C = 122 | 4C + 1 = 9 |
| Action count | F + 1 = 31 | C*M*K + 1 = 25 |

## 2. State spaces

All observations are finite float32 vectors with values in [0, 1].

**Feature agent** (blocks in this order):

| Block | Size | Meaning |
|---|---|---|
| Feature mask | F | 1 if the feature is kept, 0 if dropped |
| SHAP importance | F x C | Mean absolute SHAP value per feature and class, divided by the global maximum; 0 for dropped features (from the XAI module) |
| Mean absolute correlation | F | Redundancy: mean absolute Pearson correlation with the other features, from the original training data |
| Per-class F1 | C | Current validation F1 of each class |

**Augmentation agent:**

| Block | Size | Meaning |
|---|---|---|
| Class distribution | C | Class count divided by current training-set size |
| Class error | C | 1 minus the validation recall of each class |
| Uncertainty | C | Mean of 1 minus the maximum predicted probability, per true class |
| Weak-region score | C | Weakness of each class from the XAI module, in [0, 1] |
| Budget ratio | 1 | Remaining augmentation budget divided by the initial budget |

Undefined values (a constant feature, an empty class, a zero budget) are mapped to 0 so a state never contains NaN.

## 3. Action spaces and masking

**Feature agent.** Action `i < F` toggles feature `i` (drop it if kept, restore it if dropped); action `F` is a
No-op. Dropping is masked when only the minimum number of features (2) would remain.

**Augmentation agent.** An action is a triple (class, method, amount) encoded as

`action = class_index * M * K + method_index * K + amount_index`,

with the methods in the fixed order SMOTE, ADASYN, ROS, Gaussian and the amounts as ratios 5%, 10% and 20% of the
total budget. The last action is the No-op and is checked before decoding. The budget of a class is the majority
count minus its own count. The number of samples is

`nominal = max(1, ceil(total_budget * ratio))` and `effective = min(nominal, remaining budget, remaining class budget)`.

Budgets are upper limits, not targets. An action is **masked** when its effective amount is zero or when its method
cannot run for the chosen class. The No-op is always valid, and when the total budget is used up the Augmentation
Agent can only do nothing while feature selection continues.

## 4. Augmentation toolbox

| Method | How it creates samples | Feasible when |
|---|---|---|
| ROS | Duplicates random rows of the class | The class has at least 1 row |
| SMOTE | Interpolates between a class row and one of its nearest class neighbours | The class has at least 2 distinct rows |
| ADASYN | Like SMOTE, but rows with many neighbours from other classes are chosen more often | As SMOTE, and at least one class row has a neighbour from another class |
| Gaussian | Copies a class row and adds noise with standard deviation 0.1 x the class standard deviation of each feature | The class has at least 2 rows with some spread |

Design rules: samples are always generated from the **original** training rows and keep all original columns (the
feature mask only affects what the classifier sees); every method returns **exactly** the requested number of rows
(ADASYN is implemented directly so that its count is exact, because the library version is only approximate);
nearest-neighbour distances use features scaled by their standard deviation so one large-valued feature cannot
dominate; and a method that cannot run is **never replaced** by another one: its action is masked, and calling it
directly raises an explicit error that names the method and the reason.

## 5. Agent-environment interaction

Each agent wraps a learner that implements four methods: `select_action`, `observe`, `end_episode` and `save`. The
agent checks every state, mask and action that passes through it. In particular, it rejects any action the learner
chooses that is masked, out of range or not an integer, so a learning bug is reported at once with a clear message
instead of corrupting experience. An `AgentTeam` runs the pair: both actions are chosen from the same snapshot, both
learners receive the same shared reward once per step, and the end of an episode reaches both. Each action can also be
described as a structured, JSON-ready record with a readable sentence, which the decision logger and the explanation
module use.

Illustration (random policy, Breast Cancer, seed 0; shows the interaction, not a performance result):

| Step | Feature agent | Augmentation agent | Macro-F1 | Shared reward |
|---|---|---|---|---|
| 1 | Drop feature 14 | Augment class 0 with Gaussian (budget share 10%), adding 12 samples | 0.9435 | -0.0092 |
| 2 | Drop feature 15 | Augment class 0 with ADASYN (budget share 5%), adding 6 samples | 0.9435 | +0.0000 |
| 3 | Drop feature 23 | Augment class 0 with SMOTE (budget share 10%), adding 12 samples | 0.9440 | +0.0005 |
| 4 | Drop feature 29 | Augment class 0 with ADASYN (budget share 5%), adding 6 samples | 0.9526 | +0.0086 |
| 5 | Drop feature 1 | Augment class 0 with ADASYN (budget share 20%), adding 23 samples | 0.9435 | -0.0092 |

## 6. Baselines and their settings

| Baseline | Definition |
|---|---|
| No Augmentation | Original training data, all features |
| ROS, SMOTE, ADASYN | Every class raised to the majority count with the same toolbox and budget as the agent |
| Mutual Information | Top-k features by mutual information with the label |
| RFE | Top-k features by recursive feature elimination with the same Random Forest |
| Select-then-Augment | Mutual-information selection first, then SMOTE applied in the selected feature space |

Shared settings: Random Forest with 50 trees seeded with the run seed; stratified 70/15/15 split with the scaler fitted
on training rows only; k is chosen from 25%, 50% and 75% of the features by validation Macro-F1 (ties go to fewer
features); feature rankings use training data only and the test set is evaluated once, with the chosen feature mask.
A class for which a method is infeasible is left unchanged and reported.

Preliminary results on the Breast Cancer test set (mean ± standard deviation over 3 model seeds, development split):

| Baseline | Macro-F1 | Balanced acc. | G-mean | AUC-PR | Features kept | Samples added |
|---|---|---|---|---|---|---|
| No Augmentation | 0.878 ± 0.006 | 0.872 ± 0.004 | 0.870 ± 0.004 | 0.980 ± 0.002 | 30.0 ± 0.0 | 0 |
| ROS | 0.907 ± 0.006 | 0.900 ± 0.004 | 0.898 ± 0.004 | 0.982 ± 0.002 | 30.0 ± 0.0 | 102 |
| SMOTE | 0.896 ± 0.024 | 0.893 ± 0.023 | 0.892 ± 0.024 | 0.980 ± 0.001 | 30.0 ± 0.0 | 102 |
| ADASYN | 0.902 ± 0.009 | 0.909 ± 0.004 | 0.908 ± 0.004 | 0.978 ± 0.001 | 30.0 ± 0.0 | 102 |
| Mutual Information | 0.894 ± 0.015 | 0.887 ± 0.014 | 0.884 ± 0.014 | 0.970 ± 0.013 | 18.0 ± 7.1 | 0 |
| RFE | 0.886 ± 0.010 | 0.881 ± 0.010 | 0.879 ± 0.011 | 0.970 ± 0.012 | 18.0 ± 7.1 | 0 |
| Select-then-Augment | 0.900 ± 0.018 | 0.898 ± 0.019 | 0.898 ± 0.019 | 0.971 ± 0.014 | 18.0 ± 7.1 | 102 |

These results are preliminary: they use a stand-in data split and a small test set (86 rows), so differences between
methods are within the noise and will be recomputed on the final data pipeline.

## 7. Limitations and next steps

* The agents have only been exercised with a random masked learner; DQN and PPO integration comes from Members 2 and 3.
* The XAI state blocks are zero until the SHAP and weak-region module is connected.
* Phase 3 adds latent-space sampling as a fifth method, which changes the augmentation action count to C*5*K + 1.
  Agent sizes follow the configuration, but learners must be rebuilt. The XAI blocks can be removed from the state
  for the No-XAI-state ablation.
* Verification: 120 automated tests cover the components above; see `docs/results/member4_testing_results.md`.
