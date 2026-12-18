"""LIME explanations of individual classifier predictions (Member 6, Phase 2).

LIME is used for *individual* rows, mainly misclassified validation rows
(docs/spec.md, Section 7). It explains the classifier the agents built, not
the RL policy itself; the decision logger links both.
"""

import numpy as np

try:
    from lime.lime_tabular import LimeTabularExplainer
except ImportError:  # pragma: no cover
    LimeTabularExplainer = None


def _require_lime():
    if LimeTabularExplainer is None:
        raise ImportError(
            "The 'lime' package is required for the XAI module. "
            "Install it with: pip install lime"
        )


class LimeExplainer:
    """Wraps ``LimeTabularExplainer`` for the environment's current feature subset."""

    def __init__(self, X_train_selected, feature_names, classes,
                 num_samples=1000, random_state=42):
        _require_lime()

        self.feature_names = list(feature_names)

        self.classes = np.asarray(classes)

        self.num_samples = int(num_samples)

        self.random_state = random_state

        self.explainer = LimeTabularExplainer(
            np.asarray(X_train_selected, dtype=float),
            feature_names=self.feature_names,
            class_names=[str(c) for c in self.classes],
            mode="classification",
            discretize_continuous=True,
            random_state=random_state,
        )

    def explain(self, model, x_selected, num_features=5, label=None):
        """Explain one row. Returns a JSON-ready dictionary."""

        x_selected = np.asarray(x_selected, dtype=float).reshape(-1)

        probabilities = model.predict_proba(x_selected.reshape(1, -1))[0]

        predicted_index = int(np.argmax(probabilities))

        if label is None:
            label = predicted_index

        exp = self.explainer.explain_instance(
            x_selected,
            model.predict_proba,
            labels=(label,),
            num_features=min(num_features, x_selected.shape[0]),
            num_samples=self.num_samples,
        )

        weights = [
            {"rule": rule, "weight": float(weight)}
            for rule, weight in exp.as_list(label=label)
        ]

        return {
            "explained_class": str(self.classes[label]),
            "predicted_class": str(self.classes[predicted_index]),
            "probabilities": [float(p) for p in probabilities],
            "local_model_r2": float(exp.score) if exp.score is not None else None,
            "weights": weights,
        }


def explain_misclassified(env, feature_names=None, max_rows=3,
                          num_features=5, num_samples=1000, random_state=42):
    """LIME explanations for up to ``max_rows`` misclassified validation rows.

    ``env`` is a ``FeatureAugmentationEnv`` after ``reset()`` or ``step()``.
    Each explanation is for the TRUE class, so it shows which feature values
    pushed the model away from the right answer.
    """

    mask = np.asarray(env.feature_mask, dtype=bool)

    all_names = list(feature_names) if feature_names is not None else [
        f"f{i}" for i in range(env.n_features)
    ]

    names = [n for n, keep in zip(all_names, mask) if keep]

    X_val_sel = np.asarray(env.X_val)[:, mask]

    wrong = np.flatnonzero(np.asarray(env.y_pred) != np.asarray(env.y_val))

    if wrong.size == 0:
        return []

    explainer = LimeExplainer(
        np.asarray(env.X_train)[:, mask], names, env.classes,
        num_samples=num_samples, random_state=random_state,
    )

    results = []

    for row in wrong[:max_rows]:
        true_label = env.y_val[row]

        true_index = int(np.flatnonzero(env.classes == true_label)[0])

        explanation = explainer.explain(
            env.model, X_val_sel[row], num_features=num_features, label=true_index
        )

        explanation["validation_row"] = int(row)

        explanation["true_class"] = str(true_label)

        results.append(explanation)

    return results
