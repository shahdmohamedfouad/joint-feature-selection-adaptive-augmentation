# Explainable AI (Member 6, Phase 2)

Code: `src/xai/` (`shap_explainer.py`, `lime_explainer.py`, `explanation_manager.py`),
environment hook in `src/environment/joint_environment.py`, tests in `tests/test_xai.py`,
demo in `scripts/run_xai_demo.py`.

## 1. Methods

### 1.1 SHAP (method 1)
`shap.TreeExplainer` on the environment's Random Forest. For a fixed set of reference rows
(100 rows of the original training data, 30 in light mode, chosen once per episode with the
run seed) we compute the mean absolute SHAP value of every kept feature for every class.

`shap_fn(model, X_reference_selected, feature_mask, classes) -> (F, C)` returns this matrix in the
original feature order; dropped features are 0. `state.py` (Member 4) normalises it by the global
maximum and puts it in the Feature Selection Agent's state (block `shap`, size F x C).

**Cache.** `SHAPCache` recomputes SHAP only at reset, when the feature mask changes, or every 3 steps
(spec Section 7); otherwise the cached matrix is reused. It is cleared on reset.

### 1.2 Weak-region detection
`weak_region_fn(y_val, probabilities, classes) -> (C,)`. For the validation rows of class c:

    weak[c] = 0.5 * (share of rows predicted wrong) + 0.5 * mean(1 - p(c | x))

The second term also catches rows that are right but uncertain (close to the decision boundary).
Scores are in [0, 1]; a class with no validation rows gets 0. They fill the Augmentation Agent's
`weak_region` block and tell it which class needs synthetic samples.

### 1.3 LIME (method 2)
`LimeTabularExplainer` explains single predictions with a local linear model. Following the spec,
`explain_misclassified(env)` explains misclassified validation rows toward their TRUE class, showing
which feature ranges pushed the classifier to the wrong answer under the agents' current feature
subset and augmented training data.

### 1.4 Decision explanations and logger
`DecisionLogger` writes one JSON line per joint decision to `logs/<run_id>_decisions.jsonl`, with the
actions, reward, metrics, the XAI evidence the agents saw **before** acting, and a readable reason:

* Feature agent: SHAP rank and share of the dropped feature among kept features, plus its redundancy
  (mean |correlation|).
* Augmentation agent: weak-region score of the target class versus the weakest class.

SHAP and LIME explain the classifier, not the neural policy; the logger links them to the actions as
the evidence present in each agent's state.

`compare_shap(before, after)` compares importance before and after the agents' decisions
(Spearman rank correlation, top-k overlap, features that gained or lost importance).

## 2. Example results (seed 42, random masked agents, Member 5's processed splits)

Run: `python scripts/run_xai_demo.py --dataset wdbc` and `--dataset diabetes`.

| Dataset | Steps | Final val Macro-F1 | Features kept | Synthetic rows | SHAP rank corr. before/after |
|---|---|---|---|---|---|
| Breast Cancer (wdbc) | 9 | 0.924 | 25 / 30 | 94 | 0.350 |
| Pima Diabetes | 7 | 0.667 | 5 / 8 | 119 | 0.095 |

Example log lines (Breast Cancer):

* *Feature agent dropped 'area_worst' because it was an important feature (rank 1 of 29, 16.2% of
  SHAP importance); the agent is exploring or judging it redundant.*
* *Augmentation agent added 21 ROS samples to class 1 because it was the weakest class
  (weak-region score 0.11).*

SHAP before/after (Breast Cancer): after `area_worst` and `radius_worst` were dropped, most of their
importance moved to the correlated `perimeter_worst`, which became the top feature. The classifier
finds the same information in a related feature, so these features are redundant.

LIME (Pima, validation row 3, true class 0, predicted 1): weights are toward the TRUE class 0.
`insu <= -0.16` (+0.194) and `-0.65 < plas <= -0.05` (+0.108) support the correct class, while
`preg > 0.63` (negative weight) pushes the row toward class 1 (diabetes). The model was wrong because
the high pregnancy count outweighed the normal insulin and glucose values, which shows a case where the
classifier over-relies on one risk factor.

Figures: `results/xai/xai_demo_<dataset>_seed42/` (`shap_before_after.png`, `weak_region.png`,
`lime_example.png`, `summary.json`). Decision logs: `logs/xai_demo_<dataset>_seed42_decisions.jsonl`.

## 3. How XAI improves the system

* **Inside the loop:** agents see which features matter (SHAP) and which class is weak (weak regions)
  instead of acting blindly.
* **Transparency:** every decision has a logged, human-readable reason.
* **Trust / debugging:** LIME shows why individual patients are misclassified; before/after SHAP shows
  whether the model relies on sensible features after augmentation.

## 4. Status and limits

| Item | Status |
|---|---|
| SHAP + per-class SHAP + cache | Done, tested |
| Weak-region detection | Done, tested |
| XAI in agent states (environment) | Done, tested; `use_xai=False` gives zero blocks for ablation |
| LIME | Done, tested |
| Decision logger + explanation text | Done, tested |
| SHAP before/after comparison | Done |
| Explanations of trained DQN/PPO decisions | Waiting for Members 2 and 3 (same code, swap the learners) |
| Real datasets and final reward (Member 5) | Integrated; examples above use them |
