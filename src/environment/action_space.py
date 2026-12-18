"""Action spaces of the two agents (spec section 4).

The environment already encodes and decodes actions internally. This module is
the same logic as a small, typed, reusable object, so that agents, decision
logs, the GUI and the XAI module can read an action ID without touching the
environment's private methods. Tests compare it with the environment for every
action ID, so the two cannot drift apart.

Feature agent: ``F + 1`` actions
    ID ``i`` in ``0 .. F-1``   toggle feature ``i`` (drop if kept, restore if
                               dropped)
    ID ``F``                   No-op (keep the feature set unchanged)

Augmentation agent: ``C * M * K + 1`` actions
    ID = class_index * M * K + method_index * K + amount_index
    ID ``C * M * K``           No-op (add nothing)

    C classes, M methods (``config.AUGMENTATION_METHODS``) and K amount ratios
    (``config.AUGMENTATION_RATIOS``). The slots are fixed: two ratios that
    round to the same sample count still have different IDs.

Important: the amount of an action is a *ratio of the total budget*, turned
into a sample count by ``nominal_amounts`` and then limited by what is left
(``effective_amount``). Both formulas are at the bottom of this file.
"""

import math
from dataclasses import dataclass

import numpy as np

from configs import config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_action_id(action, n_actions):
    """Validate an action ID (NumPy ints are fine, bools and floats are not)."""

    if isinstance(action, (bool, np.bool_)) or int(action) != action:

        raise ValueError(f"Action must be an integer, got {action!r}")

    action = int(action)

    if not 0 <= action < n_actions:

        raise ValueError(
            f"Action {action} is outside the action space "
            f"[0, {n_actions - 1}]"
        )

    return action


def _positive_int(value, name):

    if isinstance(value, (bool, np.bool_)) or int(value) != value or value < 1:

        raise ValueError(f"{name} must be a positive integer, got {value!r}")

    return int(value)


# ---------------------------------------------------------------------------
# Feature agent
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureAction:
    """A decoded feature action. ``feature_index`` is None for the No-op."""

    kind: str                       # "noop" or "toggle"
    feature_index: int = None


class FeatureActionSpace:
    """``F + 1`` actions: toggle one of F features, or do nothing."""

    def __init__(self, n_features):

        self.n_features = _positive_int(n_features, "n_features")

    @classmethod
    def from_env(cls, env):

        space = cls(env.n_features)

        if space.n_actions != env.n_feature_actions:

            raise ValueError("Feature action space differs from the environment")

        return space

    @property
    def n_actions(self):

        return self.n_features + 1

    @property
    def noop_action(self):

        return self.n_features

    def is_noop(self, action):

        return _as_action_id(action, self.n_actions) == self.noop_action

    def encode_toggle(self, feature_index):
        """Action ID that toggles ``feature_index``."""

        if isinstance(feature_index, (bool, np.bool_)) \
                or int(feature_index) != feature_index \
                or not 0 <= feature_index < self.n_features:

            raise ValueError(f"Invalid feature index {feature_index!r}")

        return int(feature_index)

    def decode(self, action):

        action = _as_action_id(action, self.n_actions)

        if action == self.noop_action:

            return FeatureAction("noop")

        return FeatureAction("toggle", action)


# ---------------------------------------------------------------------------
# Augmentation agent
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AugmentationAction:
    """A decoded augmentation action (the No-op decodes to ``None``)."""

    class_index: int
    method_index: int
    amount_index: int
    method: str
    ratio: float


class AugmentationActionSpace:
    """``C * M * K + 1`` actions: (class, method, amount ratio) or No-op."""

    def __init__(self, n_classes, methods=None, ratios=None):

        self.n_classes = _positive_int(n_classes, "n_classes")

        self.methods = tuple(
            config.AUGMENTATION_METHODS if methods is None else methods
        )

        self.ratios = tuple(
            config.AUGMENTATION_RATIOS if ratios is None else ratios
        )

        if not self.methods or not self.ratios:

            raise ValueError("At least one method and one ratio are required")

    @classmethod
    def from_env(cls, env):

        space = cls(
            env.n_classes,
            env.augmentation_methods,
            env.augmentation_ratios
        )

        if space.n_actions != env.n_augmentation_actions:

            raise ValueError(
                "Augmentation action space differs from the environment"
            )

        return space

    @property
    def n_methods(self):

        return len(self.methods)

    @property
    def n_amounts(self):

        return len(self.ratios)

    @property
    def n_actions(self):

        return self.n_classes * self.n_methods * self.n_amounts + 1

    @property
    def noop_action(self):

        return self.n_actions - 1

    def is_noop(self, action):

        return _as_action_id(action, self.n_actions) == self.noop_action

    def encode(self, class_index, method_index, amount_index):
        """Action ID of (class, method, amount); the inverse of ``decode``."""

        for value, limit, name in (
            (class_index, self.n_classes, "class_index"),
            (method_index, self.n_methods, "method_index"),
            (amount_index, self.n_amounts, "amount_index"),
        ):

            if isinstance(value, (bool, np.bool_)) \
                    or int(value) != value or not 0 <= value < limit:

                raise ValueError(f"Invalid {name} {value!r} (limit {limit})")

        return (
            int(class_index) * self.n_methods * self.n_amounts
            + int(method_index) * self.n_amounts
            + int(amount_index)
        )

    def decode(self, action):
        """Return an ``AugmentationAction``, or ``None`` for the No-op.

        The No-op is checked FIRST: its ID would otherwise decode to a class
        that does not exist.
        """

        action = _as_action_id(action, self.n_actions)

        if action == self.noop_action:

            return None

        class_index, remainder = divmod(action, self.n_methods * self.n_amounts)

        method_index, amount_index = divmod(remainder, self.n_amounts)

        return AugmentationAction(
            class_index=class_index,
            method_index=method_index,
            amount_index=amount_index,
            method=self.methods[method_index],
            ratio=self.ratios[amount_index],
        )


# ---------------------------------------------------------------------------
# Budgets and amounts (spec section 4 formulas)
# ---------------------------------------------------------------------------

def class_budgets(class_counts):
    """``majority_count - class_count`` for every class."""

    counts = np.asarray(class_counts)

    return counts.max() - counts


def nominal_amounts(total_budget, ratios=None):
    """Samples requested by each ratio: ``max(1, ceil(total * ratio))``.

    All amounts are 0 when the total budget is 0.
    """

    ratios = config.AUGMENTATION_RATIOS if ratios is None else ratios

    if total_budget <= 0:

        return [0 for _ in ratios]

    return [max(1, math.ceil(total_budget * ratio)) for ratio in ratios]


def effective_amount(nominal, remaining_budget, remaining_class_budget):
    """Samples actually added: the nominal amount, capped by both budgets."""

    return int(max(0, min(nominal, remaining_budget, remaining_class_budget)))
