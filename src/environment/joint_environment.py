import math
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from configs import config
from src.augmentation.sampler import (
    SUPPORTED_METHODS,
    augment,
    can_augment
)
from src.environment.state import build_states
from src.environment.reward import (
    redundancy_fn,
    reward_components
)

from src.xai.explanation_manager import XAIStateProvider


class FeatureAugmentationEnv(gym.Env):

    def __init__(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        light_mode=False,
        use_xai=True,
        xai_refresh_interval=3,
        rf_n_jobs=1
    ):

        super().__init__()

        # 1. Store original datasets

        self.X_train_original = np.array(
            X_train, dtype=float, copy=True
        )

        self.y_train_original = np.array(
            y_train, copy=True
        )

        self.X_val = np.array(
            X_val, dtype=float, copy=True
        )

        self.y_val = np.array(
            y_val, copy=True
        )

        self._validate_data()

        # 2. Dataset dimensions

        self.n_features = self.X_train_original.shape[1]

        self.classes = np.unique(self.y_train_original)

        self.n_classes = len(self.classes)

        # 3. Environment configuration

        self.light_mode = light_mode

        if light_mode:

            self.n_estimators = config.LIGHT_N_ESTIMATORS
            self.max_steps = config.LIGHT_MAX_STEPS
            self.patience = config.LIGHT_PATIENCE

        else:

            self.n_estimators = config.N_ESTIMATORS
            self.max_steps = config.MAX_STEPS
            self.patience = config.PATIENCE

        self.min_features = config.MIN_FEATURES
        self.min_improvement = config.MIN_IMPROVEMENT
        self.random_seed = config.RANDOM_SEED
        self.rf_n_jobs = int(rf_n_jobs)

        if not 1 <= self.min_features <= self.n_features:

            raise ValueError("Invalid minimum feature count")

        # 4. Original class counts

        class_counts = []

        for c in self.classes:

            count = np.sum(self.y_train_original == c)

            class_counts.append(count)

        self.class_counts = np.array(class_counts)

        # 5. Adaptive augmentation budget

        self.majority_count = int(
            np.max(self.class_counts)
        )

        self.class_budgets = (
            self.majority_count - self.class_counts
        )

        self.total_budget = int(
            np.sum(self.class_budgets)
        )

        self.initial_budget = self.total_budget

        self.remaining_budget = self.total_budget

        self.remaining_class_budgets = (
            self.class_budgets.copy()
        )

        # 6. Augmentation configuration

        self.augmentation_methods = list(
            config.AUGMENTATION_METHODS
        )

        self.augmentation_ratios = list(
            config.AUGMENTATION_RATIOS
        )

        self.augmentation_amounts = []

        for ratio in self.augmentation_ratios:

            if self.total_budget > 0:

                amount = max(
                    1,
                    math.ceil(self.total_budget * ratio)
                )

            else:

                amount = 0

            self.augmentation_amounts.append(amount)

        # Methods offered to the agent: those named in the configuration
        # that the augmentation toolbox implements.

        self.available_augmentation_methods = [
            method for method in self.augmentation_methods
            if method in SUPPORTED_METHODS
        ]

        # 7. Action space dimensions

        self.n_feature_actions = self.n_features + 1

        self.n_augmentation_actions = (
            self.n_classes
            * len(self.augmentation_methods)
            * len(self.augmentation_amounts)
            + 1
        )

        # 8. Joint action space

        self.action_space = spaces.Dict({

            "feature_agent": spaces.Discrete(
                self.n_feature_actions
            ),

            "augmentation_agent": spaces.Discrete(
                self.n_augmentation_actions
            )

        })

        # 9. Observation space dimensions

        self.feature_state_dim = (
            2 * self.n_features
            + self.n_features * self.n_classes
            + self.n_classes
        )

        self.augmentation_state_dim = (
            4 * self.n_classes + 1
        )

        # 10. Joint observation space

        self.observation_space = spaces.Dict({

            "feature_agent": spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self.feature_state_dim,),
                dtype=np.float32
            ),

            "augmentation_agent": spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self.augmentation_state_dim,),
                dtype=np.float32
            )

        })

        # 11. Initial feature mask

        self.feature_mask = np.ones(
            self.n_features,
            dtype=bool
        )

        # 12. Working training dataset

        self.X_train = self.X_train_original.copy()

        self.y_train = self.y_train_original.copy()

        # Protect original and validation data

        self.X_train_original.setflags(write=False)
        self.y_train_original.setflags(write=False)
        self.X_val.setflags(write=False)
        self.y_val.setflags(write=False)

        # Component integration status

        self.component_status = {

            "augmentation": "full_toolbox",

            "reward": getattr(
                config, "REWARD_MODE", "final"
            ),

            "xai": "shap_weak_region" if use_xai else "disabled"

        }

        # XAI state inputs (Member 6). use_xai=False gives zero XAI blocks,
        # e.g. for component tests or the Phase 3 No-XAI-state ablation.

        self.use_xai = bool(use_xai)

        self.xai_provider = (
            XAIStateProvider(
                refresh_interval=xai_refresh_interval,
                max_reference_rows=30 if light_mode else 100,
                seed=self.random_seed
            )
            if self.use_xai else None
        )

        self.last_shap_scores = None

        self.last_weak_region_scores = None

        self._episode_started = False

    # 13. Validate input data

    def _validate_data(self):

        if self.X_train_original.ndim != 2:

            raise ValueError("X_train must be a 2D array")

        if self.X_val.ndim != 2:

            raise ValueError("X_val must be a 2D array")

        if self.y_train_original.ndim != 1:

            raise ValueError("y_train must be a 1D array")

        if self.y_val.ndim != 1:

            raise ValueError("y_val must be a 1D array")

        if len(self.X_train_original) != len(
            self.y_train_original
        ):

            raise ValueError("Training data size mismatch")

        if len(self.X_val) != len(self.y_val):

            raise ValueError("Validation data size mismatch")

        if len(self.y_train_original) == 0:

            raise ValueError("Training data is empty")

        if len(self.y_val) == 0:

            raise ValueError("Validation data is empty")

        if self.X_train_original.shape[1] != (
            self.X_val.shape[1]
        ):

            raise ValueError("Feature dimensions mismatch")

        if self.X_train_original.shape[1] < 2:

            raise ValueError("At least two features required")

        if not np.all(np.isfinite(self.X_train_original)):

            raise ValueError("Invalid training values")

        if not np.all(np.isfinite(self.X_val)):

            raise ValueError("Invalid validation values")

        if not np.issubdtype(
            self.y_train_original.dtype, np.integer
        ):

            raise ValueError("Training labels must be integers")

        if not np.issubdtype(
            self.y_val.dtype, np.integer
        ):

            raise ValueError("Validation labels must be integers")

        train_classes = np.unique(self.y_train_original)

        val_classes = np.unique(self.y_val)

        if len(train_classes) < 2:

            raise ValueError("At least two classes required")

        if not np.array_equal(
            train_classes,
            np.arange(len(train_classes))
        ):

            raise ValueError(
                "Class labels must be encoded from 0 to C-1"
            )

        if not np.array_equal(train_classes, val_classes):

            raise ValueError(
                "Training and validation classes must match"
            )

    # 14. Decode augmentation action

    def _decode_augmentation_action(self, action):

        if not self.action_space[
            "augmentation_agent"
        ].contains(action):

            raise ValueError("Invalid augmentation action")

        if action == self.n_augmentation_actions - 1:

            return None

        n_methods = len(self.augmentation_methods)

        n_amounts = len(self.augmentation_amounts)

        actions_per_class = n_methods * n_amounts

        class_index = action // actions_per_class

        remainder = action % actions_per_class

        method_index = remainder // n_amounts

        amount_index = remainder % n_amounts

        target_class = self.classes[class_index]

        method = self.augmentation_methods[method_index]

        amount = self.augmentation_amounts[amount_index]

        return target_class, method, amount

    # 15. Calculate effective augmentation amount

    def _get_effective_amount(
        self,
        target_class,
        nominal_amount
    ):

        class_index = np.where(
            self.classes == target_class
        )[0][0]

        effective_amount = min(

            nominal_amount,

            self.remaining_budget,

            self.remaining_class_budgets[class_index]

        )

        return int(max(0, effective_amount))

    # 16. Feature action masking

    def _get_feature_action_mask(self):

        action_mask = np.ones(
            self.n_feature_actions,
            dtype=bool
        )

        selected_count = np.sum(self.feature_mask)

        for i in range(self.n_features):

            if self.feature_mask[i]:

                if selected_count <= self.min_features:

                    action_mask[i] = False

        return action_mask

    # 17. Augmentation feasibility interface

    def _can_augment(
        self,
        target_class,
        method,
        amount
    ):

        # Augmentation toolbox integration: Member 4

        if amount <= 0:

            return False

        if method not in self.available_augmentation_methods:

            return False

        # The toolbox decides feasibility for the chosen method on the
        # ORIGINAL training rows. It never falls back to another method.

        return can_augment(
            self.X_train_original,
            self.y_train_original,
            target_class,
            method,
            amount
        )

    # 18. Augmentation action masking

    def _get_augmentation_action_mask(self):

        action_mask = np.ones(
            self.n_augmentation_actions,
            dtype=bool
        )

        for action in range(
            self.n_augmentation_actions - 1
        ):

            target_class, method, nominal_amount = (
                self._decode_augmentation_action(action)
            )

            effective_amount = self._get_effective_amount(
                target_class,
                nominal_amount
            )

            if not self._can_augment(
                target_class,
                method,
                effective_amount
            ):

                action_mask[action] = False

        return action_mask

    # 19. Return joint action masks

    def _get_action_masks(self):

        return {

            "feature_agent":
                self._get_feature_action_mask(),

            "augmentation_agent":
                self._get_augmentation_action_mask()

        }

    # 20. Train and evaluate Random Forest

    def _train_classifier(self):

        X_train_selected = self.X_train[
            :, self.feature_mask
        ]

        X_val_selected = self.X_val[
            :, self.feature_mask
        ]

        self.model = RandomForestClassifier(

            n_estimators=self.n_estimators,

            random_state=self.random_seed,

            n_jobs=self.rf_n_jobs

        )

        start_time = time.perf_counter()

        self.model.fit(
            X_train_selected,
            self.y_train
        )

        self.training_time = (
            time.perf_counter() - start_time
        )

        self.y_pred = self.model.predict(
            X_val_selected
        )

        self.y_prob = self.model.predict_proba(
            X_val_selected
        )

        self.current_f1 = float(
            f1_score(

                self.y_val,

                self.y_pred,

                labels=self.classes,

                average="macro",

                zero_division=0

            )
        )

        self.per_class_f1 = f1_score(

            self.y_val,

            self.y_pred,

            labels=self.classes,

            average=None,

            zero_division=0

        )

        return self.current_f1

    # 21. State construction interface

    def _get_states(
        self,
        shap_scores=None,
        weak_region_scores=None
    ):

        # XAI integration: Member 6
        # State construction: Member 4

        if self.xai_provider is not None:

            if shap_scores is None:

                shap_scores = self.xai_provider.shap_scores(self)

            if weak_region_scores is None:

                weak_region_scores = (
                    self.xai_provider.weak_region_scores(self)
                )

        self.last_shap_scores = shap_scores

        self.last_weak_region_scores = weak_region_scores

        return build_states(

            self,

            shap_scores=shap_scores,

            weak_region_scores=weak_region_scores

        )

    # 22. Build environment information

    def _get_info(
        self,
        added_samples=0,
        reward=0.0,
        termination_reason=None
    ):

        return {

            "action_masks":
                self._get_action_masks(),

            "step":
                self.current_step,

            "initial_f1":
                self.initial_f1,

            "previous_f1":
                self.previous_f1,

            "macro_f1":
                self.current_f1,

            "best_f1":
                self.best_f1,

            "per_class_f1":
                self.per_class_f1.copy(),

            "feature_mask":
                self.feature_mask.copy(),

            "selected_features":
                int(self.feature_mask.sum()),

            "samples_added":
                int(added_samples),

            "added_samples":
                int(added_samples),

            "synthetic_count":
                self.total_synthetic_samples,

            "total_synthetic_samples":
                self.total_synthetic_samples,

            "initial_budget":
                self.total_budget,

            "remaining_budget":
                self.remaining_budget,

            "class_remaining_budgets":
                self.remaining_class_budgets.copy(),

            "training_time":
                self.training_time,

            "reward":
                float(reward),

            "no_improvement_steps":
                self.no_improvement_steps,

            "terminated":
                self.terminated,

            "truncated":
                self.truncated,

            "termination_reason":
                termination_reason,

            "component_status":
                self.component_status.copy(),

            "redundancy_score":
                float(self.redundancy_score),

            "reward_components":
                dict(self.reward_components)

        }

    # 23. Reset environment

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        if seed is not None:

            self.random_seed = seed

        self.X_train = self.X_train_original.copy()

        self.y_train = self.y_train_original.copy()

        self.feature_mask = np.ones(
            self.n_features,
            dtype=bool
        )

        self.remaining_budget = self.total_budget

        self.remaining_class_budgets = (
            self.class_budgets.copy()
        )

        self.current_step = 0

        self.no_improvement_steps = 0

        self.total_synthetic_samples = 0

        self.terminated = False

        self.truncated = False

        self._train_classifier()

        self.initial_f1 = self.current_f1

        self.previous_f1 = self.current_f1

        self.best_f1 = self.current_f1

        self.improvement_reference_f1 = self.current_f1

        self.redundancy_score = 0.0

        self.reward_components = {
            "reward": 0.0,
            "f1_delta": 0.0,
            "feature_penalty": 0.0,
            "sample_penalty": 0.0,
            "redundancy_penalty": 0.0,
            "time_penalty": 0.0,
            "redundancy_score": 0.0
        }

        # Clear XAI caches for the new episode (spec Section 7)

        if self.xai_provider is not None:

            self.xai_provider.reset(self, seed=self.random_seed)

        states = self._get_states()

        info = self._get_info()

        self._episode_started = True

        return states, info

    # 24. Apply feature selection action

    def _apply_feature_action(self, action):

        if action == self.n_features:

            return

        self.feature_mask[action] = (
            not self.feature_mask[action]
        )

    # 25. Generate additional training samples

    def _generate_samples(
        self,
        target_class,
        method,
        amount
    ):

        # Augmentation toolbox integration: Member 4

        # Returns exactly `amount` new rows (all original columns) built
        # from the original training data. Raises if the method is
        # infeasible; step() masks such actions before reaching this point.

        return augment(
            self.X_train_original,
            self.y_train_original,
            target_class,
            method,
            amount,
            self.np_random
        )

    # 26. Validate additional samples

    def _validate_added_samples(
        self,
        X_new,
        y_new,
        target_class,
        amount
    ):

        if X_new.shape != (
            amount,
            self.n_features
        ):

            raise ValueError("Invalid added sample shape")

        if y_new.shape != (amount,):

            raise ValueError("Invalid added label shape")

        if not np.all(np.isfinite(X_new)):

            raise ValueError("Invalid added sample values")

        if not np.all(y_new == target_class):

            raise ValueError("Incorrect augmentation labels")

    # 27. Update dataset and budget

    def _append_samples(
        self,
        X_new,
        y_new,
        target_class
    ):

        added_samples = len(y_new)

        class_index = np.where(
            self.classes == target_class
        )[0][0]

        self.X_train = np.concatenate([

            self.X_train,

            X_new

        ], axis=0)

        self.y_train = np.concatenate([

            self.y_train,

            y_new

        ])

        self.remaining_budget -= added_samples

        self.remaining_class_budgets[class_index] -= (
            added_samples
        )

        self.total_synthetic_samples += added_samples

        return added_samples

    # 28. Shared reward interface

    def _calculate_reward(self):

        # Final reward integration: Member 5
        # (src/environment/reward.py, spec Section 5)

        n_original = len(self.X_train_original)

        if getattr(config, "REWARD_MODE", "final") == "performance_delta":

            # Core-test mode only: F1 improvement, no penalties

            self.redundancy_score = 0.0

            delta = float(self.current_f1 - self.previous_f1)

            self.reward_components = {
                "reward": delta,
                "f1_delta": delta,
                "feature_penalty": 0.0,
                "sample_penalty": 0.0,
                "redundancy_penalty": 0.0,
                "time_penalty": 0.0,
                "redundancy_score": 0.0
            }

            return delta

        self.redundancy_score = redundancy_fn(

            self.X_train_original,

            self.X_train[n_original:]

        )

        self.reward_components = reward_components(

            previous_f1=self.previous_f1,

            current_f1=self.current_f1,

            selected_features=int(self.feature_mask.sum()),

            total_features=self.n_features,

            synthetic_count=self.total_synthetic_samples,

            total_budget=self.initial_budget,

            redundancy_score=self.redundancy_score,

            training_time=self.training_time

        )

        return float(self.reward_components["reward"])

    # 29. Environment step

    def step(self, actions):

        if not self._episode_started:

            raise RuntimeError(
                "Call reset() before step()"
            )

        if self.terminated or self.truncated:

            raise RuntimeError(
                "Episode finished. Call reset()"
            )

        if not self.action_space.contains(actions):

            raise ValueError("Invalid joint action")

        feature_action = actions["feature_agent"]

        augmentation_action = actions["augmentation_agent"]

        masks = self._get_action_masks()

        # Validate both decisions

        if not masks["feature_agent"][feature_action]:

            raise ValueError(
                "Feature action is not allowed"
            )

        if not masks["augmentation_agent"][
            augmentation_action
        ]:

            raise ValueError(
                "Augmentation action is not allowed"
            )

        # Prepare augmentation samples

        decoded_action = self._decode_augmentation_action(
            augmentation_action
        )

        target_class = None

        method = None

        nominal_amount = 0

        effective_amount = 0

        added_samples = 0

        if decoded_action is not None:

            target_class, method, nominal_amount = (
                decoded_action
            )

            effective_amount = self._get_effective_amount(
                target_class,
                nominal_amount
            )

            X_new, y_new = self._generate_samples(

                target_class,

                method,

                effective_amount

            )

            X_new = np.asarray(X_new, dtype=float)

            y_new = np.asarray(y_new)

            self._validate_added_samples(

                X_new,

                y_new,

                target_class,

                effective_amount

            )

        # Store previous performance

        self.previous_f1 = self.current_f1

        # Apply feature selection

        self._apply_feature_action(feature_action)

        # Apply data augmentation

        if decoded_action is not None:

            added_samples = self._append_samples(

                X_new,

                y_new,

                target_class

            )

        # Retrain classifier

        self._train_classifier()

        # Calculate shared reward

        reward = self._calculate_reward()

        if not np.isfinite(reward):

            raise ValueError("Reward must be finite")

        # Update step counter

        self.current_step += 1

        # Track best performance

        self.best_f1 = max(

            self.best_f1,

            self.current_f1

        )

        # Track improvement

        if (
            self.current_f1
            > self.improvement_reference_f1
            + self.min_improvement
        ):

            self.improvement_reference_f1 = self.current_f1

            self.no_improvement_steps = 0

        else:

            self.no_improvement_steps += 1

        # Episode termination

        self.terminated = bool(

            self.no_improvement_steps >= self.patience

        )

        self.truncated = bool(

            not self.terminated

            and self.current_step >= self.max_steps

        )

        if self.terminated:

            termination_reason = "no_improvement"

        elif self.truncated:

            termination_reason = "max_steps"

        else:

            termination_reason = None

        # Build next observations

        next_states = self._get_states()

        # Build transition information

        info = self._get_info(

            added_samples=added_samples,

            reward=reward,

            termination_reason=termination_reason

        )

        info["feature_action"] = int(feature_action)

        info["augmentation_action"] = int(
            augmentation_action
        )

        info["target_class"] = (

            int(target_class)

            if target_class is not None

            else None

        )

        info["augmentation_method"] = method

        info["nominal_amount"] = int(nominal_amount)

        info["effective_amount"] = int(effective_amount)

        return (

            next_states,

            reward,

            self.terminated,

            self.truncated,

            info

        )