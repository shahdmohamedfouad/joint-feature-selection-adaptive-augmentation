"""Feature Selection Agent (README section 6.1).

Role
    Optimise the feature subset: remove noise and redundant features while
    protecting minority-class performance.

State  (size ``2F + F*C + C``, see ``src/environment/state.py``)
    mask         which features are currently kept
    shap         mean |SHAP| of every feature for every class (XAI input)
    correlation  how redundant every feature is with the others
    class_f1     current validation F1 of every class

Actions  (``F + 1``)
    ID ``i`` < F    toggle feature ``i``: drop it if kept, restore it if dropped
    ID ``F``        No-op
    Dropping is masked when only the minimum number of features would remain.
"""

from src.agents.base import BaseAgent
from src.environment.action_space import FeatureActionSpace
from src.environment.state import feature_state_layout


class FeatureSelectionAgent(BaseAgent):

    key = "feature_agent"

    role = (
        "Optimise the feature subset: remove noise and redundant features "
        "while protecting minority-class performance."
    )

    local_objective = "Higher macro-F1 / G-mean with fewer features."

    block_meaning = {
        "mask": "1 = feature kept, 0 = feature dropped",
        "shap": "mean |SHAP| per feature and class, divided by the global "
                "maximum; 0 for dropped features",
        "correlation": "mean |Pearson r| with the other features "
                       "(redundancy), from the original training data",
        "class_f1": "validation F1 of each class",
    }

    def __init__(self, n_features, n_classes, learner=None,
                 feature_names=None):

        super().__init__(
            FeatureActionSpace(n_features),
            feature_state_layout(n_features, n_classes),
            learner
        )

        self.n_features = n_features

        self.n_classes = n_classes

        if feature_names is not None and len(feature_names) != n_features:

            raise ValueError("feature_names must have one name per feature")

        self.feature_names = (
            None if feature_names is None else list(feature_names)
        )

    @classmethod
    def from_env(cls, env, learner=None, feature_names=None):
        """Build the agent from an environment and check the sizes agree."""

        agent = cls(env.n_features, env.n_classes, learner, feature_names)

        if agent.n_actions != env.n_feature_actions:

            raise ValueError("Agent action count differs from the environment")

        if agent.state_dim != env.observation_space[cls.key].shape[0]:

            raise ValueError("Agent state size differs from the environment")

        return agent

    def describe_action(self, action, feature_mask_before=None):
        """Explain an action as a dictionary with a readable ``text``.

        ``feature_mask_before`` is the feature mask BEFORE the action was
        applied (the ``info["feature_mask"]`` of the previous step). It decides
        whether toggling means "drop" or "restore"; without it the kind is
        reported as the neutral "toggle".
        """

        decoded = self.action_space.decode(action)

        result = {
            "agent": self.key,
            "action": int(action),
            "kind": "noop",
            "feature_index": None,
            "feature_name": None,
            "text": "No-op: keep the feature set unchanged",
        }

        if decoded.kind == "noop":

            return result

        index = decoded.feature_index

        name = None if self.feature_names is None else self.feature_names[index]

        label = f"feature {index}" + (f" ({name})" if name else "")

        if feature_mask_before is None:

            kind, verb = "toggle", "Toggle"

        else:

            if len(feature_mask_before) != self.n_features:

                raise ValueError("feature_mask_before has the wrong length")

            kind, verb = (
                ("drop", "Drop") if feature_mask_before[index]
                else ("restore", "Restore")
            )

        result.update(
            kind=kind,
            feature_index=index,
            feature_name=name,
            text=f"{verb} {label}"
        )

        return result

    def spec(self):

        result = super().spec()

        result["actions"] = (
            f"0..{self.n_features - 1} toggle a feature; "
            f"{self.noop_action} = No-op"
        )

        return result
