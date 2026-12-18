# Member 4 - Testing Results (Phase 2)

Scope: the components owned by Member 4 - state builders, augmentation toolbox and its environment
integration, feature-selection methods, baselines, and the agent definitions.
Date of this run: 15 Dec 2026. All results below are **development results**, not final experimental evidence
(spec section 11).

## 1. Summary

| Result | Value |
|---|---|
| pytest tests (Member 4 modules) | **120 passed, 0 failed** |
| Environment test script (Member 1, `tests/test_environment.py`) | **29 check sections, all passed** |
| Repeated runs for flakiness | 3 consecutive full runs, identical results |
| Run time of the full suite | about 12 to 14 seconds (26 seconds on the Windows machine) |
| Environments tested | Python 3.12.3 (numpy 2.5.4, scikit-learn 1.9.1, gymnasium 1.4.0) and Windows with Python 3.10 (all 120 passed) |

## 2. How to run

Run from the project root (the folder that contains `src/`):

```
python -m tests.test_environment
python -m tests.test_state
python -m tests.test_augmentation
python -m tests.test_feature_selection
python -m tests.test_baselines
python -m tests.test_agents
python -m pytest tests -q
```

A passing run of each `tests.test_*` module prints one `PASS` line per test and ends with
`All N ... tests passed!`. Silence means the file is empty, not that it passed.

## 3. Results by module

| Test file | Tests | What it covers |
|---|---|---|
| `tests/test_state.py` | 25 | State builders and state layouts |
| `tests/test_augmentation.py` | 33 | The four augmentation methods and their integration in the environment |
| `tests/test_feature_selection.py` | 11 | Mutual-information and RFE rankings, top-k masks, choice of k |
| `tests/test_baselines.py` | 18 | The seven baselines, metrics, summaries |
| `tests/test_agents.py` | 33 | Action spaces, both agents, the agent team, the shared loop |
| **Total (pytest)** | **120** | |
| `tests/test_environment.py` | 29 sections | Member 1's environment checks (two sections updated, see section 5) |

## 4. What is verified

### 4.1 State builders (`src/environment/state.py`)
* Observation sizes are `2F + F*C + C` and `4C + 1` and fit `env.observation_space` (binary, 3-class).
* Blocks are in the documented order. Correlation, class-error and uncertainty blocks equal hand-computed values.
* SHAP block: normalised by the global maximum, excluded features are zero and cannot set the maximum,
  all-zero input stays zero, NaN and infinity are sanitised, a wrong shape raises `ValueError`.
* Zero denominators (no initial budget, empty class) give 0, never NaN.
* The correlation block is computed once and cached.
* Named layouts (block name to slice) match the vectors the builders produce, so other modules can find a block
  without counting indices. Removing or zeroing blocks works on single states and on batches.

### 4.2 Augmentation toolbox (`src/augmentation/`)
* **Exact counts:** ROS, SMOTE, ADASYN and Gaussian each return exactly `n` rows with the original number of
  columns and the target label, for both classes and for n = 1, 2, 6, 23 and 500 (larger than the class itself).
* **Method behaviour:** ROS rows are exact copies of class rows; SMOTE points stay inside the class bounding box and,
  for a two-row class, exactly on the segment between the rows; Gaussian noise has the configured spread (measured on
  20,000 samples) and constant features get no noise; ADASYN concentrates on the hard region while SMOTE does not;
  ADASYN density ratios equal a hand-computed example and are identical when computed in chunks.
* **No silent substitution:** a class with one row, identical rows, no neighbour from another class, no rows at all,
  or a non-positive count makes the method infeasible. `can_augment` returns `False` and `augment` raises
  `InfeasibleAugmentationError` naming the method and the reason. An unknown method name raises
  `UnknownMethodError` instead of returning `False`.
* **Safety:** inputs are never modified; the same seed gives identical samples; a generator that returns the wrong
  size or non-finite values is rejected; the ADASYN cache is used only for read-only arrays and never returns stale
  results for an array edited in place.
* **Environment integration:** all 12 class-0 actions (4 methods x 3 amounts) run through `step()` and add exactly
  the effective amount; the amount is capped by the remaining budget; budgets are charged with the real number of
  rows; masked actions are rejected without changing the environment and without falling back to ROS; the 3-class
  action encoding follows the specification formula; random masked-policy episodes always stay valid; original
  training arrays stay protected.

### 4.3 Feature selection (`src/feature_selection/`)
* Rankings are permutations of the features and deterministic for a fixed seed.
* On synthetic data with two informative columns, both Mutual Information and RFE rank those two first.
* **One RFE run equals RFE for each k:** the top-k of the single elimination run matches scikit-learn's
  `RFE(n_features_to_select=k)` for k = 2, 3, 5 and 7. This justifies running RFE once per dataset and seed.
* Top-k masks are nested; candidate feature counts for 30 features are 8, 15 and 23; ties on validation score go to the
  smaller k.

### 4.4 Baselines (`src/evaluation/baselines.py`)
* All seven baselines run on binary and multi-class data and return a consistent, JSON-serialisable result.
* Augmentation baselines raise every class to the majority count, which equals the environment budget.
* **Independent recomputation:** validation and test Macro-F1 of No Augmentation, Mutual Information and RFE equal
  a Random Forest trained by hand on the reported columns.
* **No test-set leakage:** replacing the test set with unrelated data leaves the chosen features, the candidate scores
  and the validation metrics unchanged, while the test metrics change (the test set is used last).
* **No silent substitution:** for a class with one row, SMOTE and ADASYN skip it and record the reason; only ROS can
  raise it. Class counts confirm no ROS rows were added by SMOTE.
* Results are reproducible for a fixed seed. Metric functions match hand-computed values, including perfect and
  worst cases.

### 4.5 Agents (`src/agents/`, `src/environment/action_space.py`)
* **Agreement with the environment:** the action spaces decode every action ID exactly as the environment does, for
  three environments (2, 3 and 4 classes). The amount formulas match the environment for 30 random budget situations.
* The encoding is the exact inverse of the decoding for all 36 actions of a 3-class space, and the No-op is
  checked before decoding.
* **Safety net around learners:** a learner that returns a masked action, an out-of-range action, a float, a boolean,
  `None` or a string is caught with a clear `ValueError`. States and masks are validated (shape, finite values,
  range, Boolean dtype, at least one valid action). A transition whose action was masked, or whose reward is not
  finite, is refused before it reaches the learner.
* **Shared loop:** both actions are chosen from the same snapshot; each learner receives its own transition with the
  same shared reward exactly once per step; `end_episode` reaches both; checked on 3 environments.
* Action descriptions are JSON-serialisable and agree with what the environment actually did (drop versus restore,
  class, method and number of rows added).
* The XAI blocks can be removed or zeroed for the Phase 3 No-XAI-state ablation.

## 5. Issues found and how they were resolved

| # | Finding | Type | Resolution |
|---|---|---|---|
| 1 | `test_environment.py` sections 8 and 22 assumed only ROS existed: they expected valid augmentation actions `[6, 7, 8, 24]` and expected action 0 (SMOTE) to be rejected. | Expected change after integration | Verified that the new mask (actions 0 to 11 plus 24) follows the specification budget rules, then updated both checks. Section 22 now tests a genuinely masked action (class 1, zero budget). |
| 2 | `FeatureSelectionAgent.from_env` referenced `self` inside a classmethod. | **Defect in new code** | Found by review right after writing, before any test ran; fixed. |
| 3 | Gaussian noise test measured the spread of the absolute residual (the standard deviation of the absolute value of a normal variable is only about 0.60 times its sigma). | Test error | Test changed to the signed residual; the method itself was correct. |
| 4 | Environment tests used 4 steps in light mode, but light mode ends an episode after 3 steps without improvement. | Test error | Those tests now use full mode (patience 5). |
| 5 | A baseline test assumed ADASYN could augment a well-separated class. The toolbox correctly refused it (no neighbour from another class). | Test error | Test now asserts the real rule. |
| 6 | An agent test used class labels 3 and 7. The environment requires labels 0 to C-1 (data contract). | Test error | Replaced with a test documenting that contract. |
| 7 | Identical Macro-F1 for No Augmentation, Mutual Information and RFE looked suspicious. | Doubt, resolved | Independent recomputation showed the same confusion matrix on different feature sets: a genuine coincidence on an 86-row test set. |

## 6. Not covered yet (known limitations)

* **No DQN or PPO has been run against the agents.** Only a masked random learner was used, so integration with
  Members 2 and 3 is untested.
* **XAI inputs are placeholders:** the environment passes no SHAP or weak-region values yet, so those state blocks are
  zero until Member 6's module is integrated.
* **The reward is the environment's placeholder** (change in Macro-F1); Member 5's final reward is not integrated.
* **Data:** only Breast Cancer and small synthetic datasets were used. The baselines use a stand-in split
  (`quick_split`) and a local copy of the metrics, not Member 5's data pipeline and metrics module.
* **Scale:** the cost of the toolbox on large datasets (for example Credit Card Fraud in Phase 3) has not been
  measured. The ADASYN neighbour search is chunked and cached for that reason, but this is untested at scale.
* **Statistics:** the multi-seed results vary only the model seed on a fixed split, and the test set has 86 rows, so
  small differences between methods are not meaningful.
* AUC-PR is defined here as the one-vs-rest average precision averaged over classes; it must be aligned with
  Member 5's definition.

## 7. Development baseline results (Breast Cancer)

Setup: stratified 70/15/15 split (seed 42, scaler fitted on training rows), Random Forest with 50 trees, model seeds
42, 43 and 44, mean ± standard deviation over the three seeds. Reproduce with `python -m scripts.run_baselines`.
Values may differ slightly with other library versions.

**Test set**

| Baseline | Macro-F1 | Balanced acc. | G-mean | AUC-PR | Features kept | Samples added |
|---|---|---|---|---|---|---|
| No Augmentation | 0.878 ± 0.006 | 0.872 ± 0.004 | 0.870 ± 0.004 | 0.980 ± 0.002 | 30.0 ± 0.0 | 0 |
| ROS | 0.907 ± 0.006 | 0.900 ± 0.004 | 0.898 ± 0.004 | 0.982 ± 0.002 | 30.0 ± 0.0 | 102 |
| SMOTE | 0.896 ± 0.024 | 0.893 ± 0.023 | 0.892 ± 0.024 | 0.980 ± 0.001 | 30.0 ± 0.0 | 102 |
| ADASYN | 0.902 ± 0.009 | 0.909 ± 0.004 | 0.908 ± 0.004 | 0.978 ± 0.001 | 30.0 ± 0.0 | 102 |
| Mutual Information | 0.894 ± 0.015 | 0.887 ± 0.014 | 0.884 ± 0.014 | 0.970 ± 0.013 | 18.0 ± 7.1 | 0 |
| RFE | 0.886 ± 0.010 | 0.881 ± 0.010 | 0.879 ± 0.011 | 0.970 ± 0.012 | 18.0 ± 7.1 | 0 |
| Select-then-Augment | 0.900 ± 0.018 | 0.898 ± 0.019 | 0.898 ± 0.019 | 0.971 ± 0.014 | 18.0 ± 7.1 | 102 |

**Validation set**

| Baseline | Macro-F1 | Balanced acc. | G-mean | AUC-PR | Features kept | Samples added |
|---|---|---|---|---|---|---|
| No Augmentation | 0.971 ± 0.006 | 0.978 ± 0.004 | 0.978 ± 0.005 | 1.000 ± 0.000 | 30.0 ± 0.0 | 0 |
| ROS | 0.979 ± 0.006 | 0.984 ± 0.004 | 0.984 ± 0.005 | 1.000 ± 0.000 | 30.0 ± 0.0 | 102 |
| SMOTE | 0.983 ± 0.006 | 0.987 ± 0.004 | 0.987 ± 0.005 | 0.999 ± 0.001 | 30.0 ± 0.0 | 102 |
| ADASYN | 0.979 ± 0.006 | 0.984 ± 0.004 | 0.984 ± 0.005 | 0.998 ± 0.001 | 30.0 ± 0.0 | 102 |
| Mutual Information | 0.983 ± 0.006 | 0.987 ± 0.004 | 0.987 ± 0.005 | 0.999 ± 0.001 | 18.0 ± 7.1 | 0 |
| RFE | 0.983 ± 0.006 | 0.987 ± 0.004 | 0.987 ± 0.005 | 0.999 ± 0.001 | 18.0 ± 7.1 | 0 |
| Select-then-Augment | 0.975 ± 0.000 | 0.981 ± 0.000 | 0.981 ± 0.000 | 1.000 ± 0.001 | 18.0 ± 7.1 | 102 |

Reading the tables: validation scores are much higher than test scores for every method. This reflects one small
split, not leakage (see section 4.4). Differences between methods on the test set are within what one or two extra
test errors would produce, so these numbers must not be used to rank methods in the final report. Rerun on
Member 5's pipeline with the final multi-seed protocol.

## 8. Illustration: a random-policy episode

Two `RandomMaskedLearner` objects driving the agents and the environment (Breast Cancer, seed 0, light mode off,
initial Macro-F1 0.9526). The episode ends after 5 steps with `no_improvement`, 25 features kept and
59 synthetic samples added (budget 56 of 115 left). This shows that the pieces work together; it is not a performance result.

| Step | Feature agent | Augmentation agent | Macro-F1 | Shared reward |
|---|---|---|---|---|
| 1 | Drop feature 14 | Augment class 0 with Gaussian (budget share 10%), adding 12 samples | 0.9435 | -0.0092 |
| 2 | Drop feature 15 | Augment class 0 with ADASYN (budget share 5%), adding 6 samples | 0.9435 | +0.0000 |
| 3 | Drop feature 23 | Augment class 0 with SMOTE (budget share 10%), adding 12 samples | 0.9440 | +0.0005 |
| 4 | Drop feature 29 | Augment class 0 with ADASYN (budget share 5%), adding 6 samples | 0.9526 | +0.0086 |
| 5 | Drop feature 1 | Augment class 0 with ADASYN (budget share 20%), adding 23 samples | 0.9435 | -0.0092 |

## 9. Component status (spec section 11)

| Component | Owner | Status |
|---|---|---|
| State builders | Member 4 | Complete and tested |
| Augmentation toolbox (ROS, SMOTE, ADASYN, Gaussian) and masking | Member 4 | Complete and tested |
| Environment integration of the toolbox | Member 4 / Member 1 | Complete and tested (5 small edits) |
| Feature-selection methods and 7 baselines | Member 4 | Complete; development results only |
| Agent definitions and agent team | Member 4 | Complete and tested |
| DQN / PPO adapters | Members 2 and 3 | Not yet integrated |
| Real SHAP / weak-region inputs | Member 6 | Not yet integrated |
| Final reward, data pipeline, metrics module | Member 5 | Not yet integrated |
