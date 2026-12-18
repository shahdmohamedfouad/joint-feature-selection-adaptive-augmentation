"""Adaptive Data Augmentation Agent (README section 6.2).

Role
    Decide WHERE (which class), HOW (which method) and HOW MUCH to augment,
    based on where the model actually fails.

State  (size ``4C + 1``, see ``src/environment/state.py``)
    class_counts  share of the training set held by each class
    class_errors  1 - validation recall of each class
    uncertainty   mean (1 - max predicted probability) per true class
    weak_region   weak-region score of each class (XAI input)
    budget_ratio  remaining augmentation budget / initial budget

Actions  (``C * M * K + 1``)
    ID = class_index * M * K + method_index * K + amount_index
    The last ID is the No-op. An action is masked when it would add nothing
    (class budget or total budget used up) or when the method cannot run for
    that class (for example SMOTE on a class with a single row).
"""

from src.agents.base import BaseAgent
from src.environment.action_space import AugmentationActionSpace
from src.environment.state import augmentation_state_layout


class AugmentationAgent(BaseAgent):

    key = "augmentation_agent"

    role = (
        "Decide where (class), how (method) and how much (amount) to "
        "augment, based on where the model actually fails."
    )

    local_objective = (
        "Improve minority-class recall / F1 with the fewest, "
        "highest-quality synthetic samples."
    )

    block_meaning = {
        "class_counts": "current class count / current training-set size",
        "class_errors": "1 - validation recall of each class",
        "uncertainty": "mean (1 - max predicted probability) over the "
                       "validation rows of each class",
        "weak_region": "weak-region score of each class, in [0, 1]",
        "budget_ratio": "remaining augmentation budget / initial budget",
    }

    def __init__(self, n_classes, methods=None, ratios=None, learner=None,
                 class_labels=None):

        super().__init__(
            AugmentationActionSpace(n_classes, methods, ratios),
            augmentation_state_layout(n_classes),
            learner
        )

        self.n_classes = n_classes

        if class_labels is not None and len(class_labels) != n_classes:

            raise ValueError("class_labels must have one label per class")

        self.class_labels = (
            list(range(n_classes)) if class_labels is None
            else [int(label) for label in class_labels]
        )

    @classmethod
    def from_env(cls, env, learner=None):
        """Build the agent from an environment and check the sizes agree."""

        agent = cls(
            env.n_classes,
            env.augmentation_methods,
            env.augmentation_ratios,
            learner,
            class_labels=env.classes.tolist()
        )

        if agent.n_actions != env.n_augmentation_actions:

            raise ValueError("Agent action count differs from the environment")

        if agent.state_dim != env.observation_space[cls.key].shape[0]:

            raise ValueError("Agent state size differs from the environment")

        return agent

    @property
    def methods(self):

        return self.action_space.methods

    @property
    def ratios(self):

        return self.action_space.ratios

    def describe_action(self, action, effective_amount=None):
        """Explain an action as a dictionary with a readable ``text``.

        ``effective_amount`` (optional) is the number of rows actually added,
        as reported by the environment in ``info["effective_amount"]``.
        """

        decoded = self.action_space.decode(action)

        if decoded is None:

            return {
                "agent": self.key,
                "action": int(action),
                "kind": "noop",
                "class_index": None,
                "class_label": None,
                "method": None,
                "amount_ratio": None,
                "effective_amount": 0,
                "text": "No-op: add no synthetic samples",
            }

        label = self.class_labels[decoded.class_index]

        text = (
            f"Augment class {label} with {decoded.method} "
            f"(budget share {decoded.ratio:.0%})"
        )

        if effective_amount is not None:

            text += f", adding {int(effective_amount)} samples"

        return {
            "agent": self.key,
            "action": int(action),
            "kind": "augment",
            "class_index": decoded.class_index,
            "class_label": label,
            "method": decoded.method,
            "method_index": decoded.method_index,
            "amount_index": decoded.amount_index,
            "amount_ratio": decoded.ratio,
            "effective_amount": (
                None if effective_amount is None else int(effective_amount)
            ),
            "text": text,
        }

    def spec(self):

        result = super().spec()

        result["methods"] = list(self.methods)

        result["amount_ratios"] = list(self.ratios)

        result["actions"] = (
            "class_index * M * K + method_index * K + amount_index; "
            f"{self.noop_action} = No-op"
        )

        return result
