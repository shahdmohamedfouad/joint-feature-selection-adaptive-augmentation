# Member 6 – Explainable AI (XAI) Results

## 1. Scope
This work covers SHAP explanations, LIME local explanations, before/after augmentation comparison, action-space counterfactual explanations, and explanation stability across random seeds. The optional GUI was excluded.

## 2. SHAP and LIME
- SHAP computes feature importance per class and maps values back to the original feature space.
- Multi-class outputs are supported through class-wise SHAP values.
- LIME explains individual classifier predictions, with support for explaining a selected class.
- Existing XAI demo outputs include SHAP before/after plots, LIME examples, weak-region plots, and summary files.

## 3. Counterfactual Explanations
The counterfactual module identifies the closest valid alternative action for the Feature Selection Agent and Augmentation Agent.
- Feature-selection alternatives are evaluated in the current action space.
- Augmentation alternatives are compared by target class, augmentation method, and augmentation amount.
- The explanation reports the original action, alternative action, changed dimensions, and distance.
- This is an action-space alternative, not proof that the learned policy would change its selected action.

Validation: `pytest tests/test_counterfactual.py -v` – 6 tests passed.

## 4. Explanation Stability
Stability was evaluated using existing XAI demo summaries across available seeds. Pairwise Top-5 overlap uses Jaccard similarity.

| Dataset | Seeds | Mean Macro-F1 | Mean SHAP Spearman | Top-5 overlap before | Top-5 overlap after |
|---|---:|---:|---:|---:|---:|
| Credit Card | 3 | 0.9341 | 0.5824 | 0.5873 | 0.5873 |
| Diabetes | 1 | 0.6665 | 0.0952 | N/A | N/A |
| Dry Bean | 3 | 0.9240 | 0.3892 | 0.3889 | 0.2632 |
| WDBC | 1 | 0.9238 | 0.3504 | N/A | N/A |

For Diabetes and WDBC, only one seed was available, so pairwise cross-seed stability could not be calculated. Their reported standard deviations are zero because there is only one observation; this does not indicate zero variability across seeds.

## 5. Before/After Augmentation
The existing demo summaries compare SHAP feature importance before and after augmentation. Across the available multi-seed results:
- Credit Card maintained the same mean pairwise Top-5 overlap (0.5873).
- Dry Bean showed a lower mean pairwise Top-5 overlap after augmentation (0.3889 to 0.2632).

These results indicate that augmentation can change the consistency of the most important features across seeds; it does not establish that lower overlap is necessarily worse.

## 6. Artifacts
- `src/xai/shap_explainer.py`
- `src/xai/lime_explainer.py`
- `src/xai/counterfactual.py`
- `scripts/evaluate_xai_stability.py`
- `results/xai/`
- `results/xai/stability/pairwise_stability.csv`
- `results/xai/stability/stability_summary.json`

## 7. Limitations
- Multi-seed stability is available for Credit Card and Dry Bean only.
- DQN/PPO explanation comparisons were not established by the stability experiment.
- Counterfactual explanations identify the closest valid alternative action; they do not currently search for the smallest intervention that demonstrably flips the learned policy decision.
- No XAI GUI was implemented, as it was excluded from this work.

## 8. Conclusion
The XAI implementation provides class-wise SHAP explanations, local LIME explanations, before/after augmentation comparisons, action-space counterfactual alternatives, and a reproducible stability evaluation from existing runs. The reported limitations distinguish completed experiments from work not supported by the available results.
