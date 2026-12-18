"""XAI integration: state provider, decision explanations and decision logger.

* ``XAIStateProvider`` is owned by the environment. It produces the SHAP
  matrix (cached) and the weak-region scores that go into the agents' states.
* ``explain_feature_decision`` / ``explain_augmentation_decision`` turn an
  agent action plus the XAI evidence seen *before* the action into a
  readable reason.
* ``DecisionLogger`` writes one JSON object per transition to a ``.jsonl``
  file under ``logs/`` (docs/spec.md, Section 9).

Note: SHAP and LIME explain the Random Forest. They are linked to the RL
decisions as the evidence the agents observed in their state; they are not a
direct explanation of the neural policy (spec Section 7).
"""

import json
import os
import time

import numpy as np

from src.xai.shap_explainer import (
    DEFAULT_MAX_REFERENCE_ROWS,
    DEFAULT_REFRESH_INTERVAL,
    SHAPCache,
    shap_fn,
    weak_region_fn,
)


# -------------------------------------------------------------------------
# 1. State provider used by the environment
# -------------------------------------------------------------------------

class XAIStateProvider:
    """Computes the XAI inputs of ``build_states`` for the current environment state."""

    def __init__(self, refresh_interval=DEFAULT_REFRESH_INTERVAL,
                 max_reference_rows=DEFAULT_MAX_REFERENCE_ROWS, seed=42):
        self.refresh_interval = int(refresh_interval)
        self.max_reference_rows = int(max_reference_rows)
        self.seed = seed
        self.cache = SHAPCache(refresh_interval)
        self.reference_index = None
        self.last_shap = None
        self.last_weak_region = None

    def reset(self, env, seed=None):
        """Clear caches and pick fixed reference rows from the ORIGINAL training data."""

        self.cache.clear()

        n_rows = env.X_train_original.shape[0]

        rng = np.random.default_rng(self.seed if seed is None else seed)

        if n_rows <= self.max_reference_rows:
            self.reference_index = np.arange(n_rows)
        else:
            self.reference_index = np.sort(
                rng.choice(n_rows, self.max_reference_rows, replace=False)
            )

        self.last_shap = None
        self.last_weak_region = None

    def shap_scores(self, env):
        if self.reference_index is None:
            self.reset(env)

        mask = np.asarray(env.feature_mask, dtype=bool)

        def _compute():
            X_ref = np.asarray(env.X_train_original)[self.reference_index][:, mask]
            return shap_fn(env.model, X_ref, mask, env.classes)

        self.last_shap = self.cache.get(env.current_step, mask, _compute)

        return self.last_shap

    def weak_region_scores(self, env):
        self.last_weak_region = weak_region_fn(env.y_val, env.y_prob, env.classes)
        return self.last_weak_region

    def compute(self, env):
        """Return ``(shap_scores (F, C), weak_region_scores (C,))``."""

        return self.shap_scores(env), self.weak_region_scores(env)


# -------------------------------------------------------------------------
# 2. Readable reasons for agent decisions
# -------------------------------------------------------------------------

def _name(feature_names, i):
    return feature_names[i] if feature_names is not None else f"f{i}"


def explain_feature_decision(action, feature_mask_before, shap_before,
                             correlation=None, feature_names=None):
    """Reason for the Feature Selection Agent's action.

    ``shap_before`` is the (F, C) SHAP matrix the agent saw before acting.
    """

    mask = np.asarray(feature_mask_before, dtype=bool)
    n_features = mask.shape[0]
    action = int(action)

    if action >= n_features:
        return {"decision": "no_op", "text": "Feature agent kept the current feature subset (No-op)."}

    importance = np.asarray(shap_before, dtype=float).sum(axis=1)
    kept = np.flatnonzero(mask)
    name = _name(feature_names, action)

    evidence = {"feature": name, "feature_index": action}

    if correlation is not None:
        evidence["redundancy"] = float(correlation[action])

    if mask[action]:
        # Dropping a kept feature: where does it rank among kept features?
        kept_importance = importance[kept]
        rank = int(np.sum(kept_importance > importance[action])) + 1
        share = float(importance[action] / kept_importance.sum()) if kept_importance.sum() > 0 else 0.0
        evidence.update({
            "decision": "drop",
            "shap_importance": float(importance[action]),
            "shap_rank_among_kept": rank,
            "kept_features": int(kept.size),
            "shap_share": share,
        })
        if rank > kept.size / 2:
            why = (f"it was in the less important half (rank {rank} of {kept.size}, "
                   f"{share:.1%} of total SHAP importance)")
        else:
            why = (f"it was an important feature (rank {rank} of {kept.size}, {share:.1%} of SHAP "
                   "importance); the agent is exploring or judging it redundant")
        if correlation is not None and correlation[action] >= 0.5:
            why += f", and it is strongly correlated with other features (mean |r| = {correlation[action]:.2f})"
        evidence["text"] = f"Feature agent dropped '{name}' because {why}."
    else:
        evidence.update({"decision": "restore"})
        evidence["text"] = (
            f"Feature agent restored '{name}' (dropped features have no SHAP value; "
            "the agent tests whether bringing it back helps)."
        )

    return evidence


def explain_augmentation_decision(info, weak_region_before, class_f1_before=None,
                                  classes=None):
    """Reason for the Augmentation Agent's action, from the step ``info``."""

    target = info.get("target_class")

    if target is None:
        return {"decision": "no_op", "text": "Augmentation agent added no samples (No-op)."}

    weak = np.asarray(weak_region_before, dtype=float)
    classes = np.asarray(classes) if classes is not None else np.arange(weak.size)
    c = int(np.flatnonzero(classes == target)[0]) if np.any(classes == target) else int(target)
    weakest = int(np.argmax(weak))

    evidence = {
        "decision": "augment",
        "target_class": str(target),
        "method": info.get("augmentation_method"),
        "effective_amount": int(info.get("effective_amount", 0)),
        "weak_region_score": float(weak[c]),
        "weakest_class": str(classes[weakest]),
    }

    if class_f1_before is not None:
        evidence["class_f1_before"] = float(class_f1_before[c])

    if c == weakest:
        why = f"it was the weakest class (weak-region score {weak[c]:.2f})"
    else:
        why = (f"of exploration; its weak-region score was {weak[c]:.2f} while the weakest "
               f"class was {classes[weakest]} ({weak[weakest]:.2f})")

    evidence["text"] = (
        f"Augmentation agent added {evidence['effective_amount']} {evidence['method']} samples "
        f"to class {target} because {why}."
    )

    return evidence


# -------------------------------------------------------------------------
# 3. Decision logger
# -------------------------------------------------------------------------

def _to_json(value):
    if isinstance(value, dict):
        return {str(k): _to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _to_json(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


class DecisionLogger:
    """Writes one JSON line per joint decision, with its XAI explanation."""

    def __init__(self, log_dir="logs", run_id=None, dataset="unknown",
                 algorithm="unknown", seed=None, mode="full", feature_names=None):
        os.makedirs(log_dir, exist_ok=True)
        self.run_id = run_id or time.strftime("run_%Y%m%d_%H%M%S")
        self.path = os.path.join(log_dir, f"{self.run_id}_decisions.jsonl")
        self.meta = {"run_id": self.run_id, "dataset": dataset,
                     "algorithm": algorithm, "seed": seed, "mode": mode}
        self.feature_names = feature_names
        self.records = []
        open(self.path, "w").close()

    def log_step(self, episode, env, actions, info, *, shap_before, weak_before,
                 mask_before, class_f1_before=None, descriptions=None, step_time=None):
        """Log one transition. ``*_before`` values are what the agents saw before acting."""

        correlation = getattr(env, "_state_corr_cache", None)

        record = dict(self.meta)
        record.update({
            "episode": int(episode),
            "step": int(info.get("step", env.current_step)),
            "actions": {k: int(v) for k, v in actions.items()},
            "action_descriptions": descriptions,
            "reward": info.get("reward"),
            "macro_f1": info.get("macro_f1"),
            "per_class_f1": info.get("per_class_f1"),
            "selected_features": info.get("selected_features"),
            "added_samples": info.get("added_samples"),
            "remaining_budget": info.get("remaining_budget"),
            "terminated": info.get("terminated"),
            "truncated": info.get("truncated"),
            "termination_reason": info.get("termination_reason"),
            "xai_before": {
                "shap_global": np.asarray(shap_before).sum(axis=1),
                "weak_region": weak_before,
            },
            "explanation": {
                "feature_agent": explain_feature_decision(
                    actions["feature_agent"], mask_before, shap_before,
                    correlation=correlation, feature_names=self.feature_names),
                "augmentation_agent": explain_augmentation_decision(
                    info, weak_before, class_f1_before, env.classes),
            },
            "step_time": step_time,
        })

        record = _to_json(record)
        self.records.append(record)

        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        return record
