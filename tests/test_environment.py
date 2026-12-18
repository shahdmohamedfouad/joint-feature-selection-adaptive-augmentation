
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.environment.joint_environment import FeatureAugmentationEnv


# =========================================
# 1. Prepare test dataset
# =========================================

X, y = load_breast_cancer(return_X_y=True)

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================================
# 2. Create environment
# =========================================

env = FeatureAugmentationEnv(
    X_train,
    y_train,
    X_val,
    y_val,
    light_mode=False
)


# =========================================
# 3. Environment initialization
# =========================================

print("\n--- Environment Initialization ---")

assert env.n_features == 30

assert env.n_classes == 2

assert env.n_estimators == 50

assert env.max_steps == 20

assert env.patience == 5

assert env.min_features == 2

print("Features:", env.n_features)

print("Classes:", env.n_classes)

print("Environment initialization passed!")


# =========================================
# 4. Adaptive budget
# =========================================

print("\n--- Adaptive Budget ---")

assert np.array_equal(
    env.class_counts,
    [170, 285]
)

assert np.array_equal(
    env.class_budgets,
    [115, 0]
)

assert env.total_budget == 115

assert env.initial_budget == 115

assert env.remaining_budget == 115

assert env.augmentation_amounts == [6, 12, 23]

print("Class counts:", env.class_counts)

print("Class budgets:", env.class_budgets)

print("Initial budget:", env.total_budget)

print("Augmentation amounts:", env.augmentation_amounts)

print("Adaptive budget passed!")


# =========================================
# 5. Action space dimensions
# =========================================

print("\n--- Action Spaces ---")

assert env.n_feature_actions == 31

assert env.n_augmentation_actions == 25

assert env.action_space["feature_agent"].n == 31

assert env.action_space["augmentation_agent"].n == 25

print("Feature actions:", env.n_feature_actions)

print("Augmentation actions:", env.n_augmentation_actions)

print("Action spaces passed!")


# =========================================
# 6. Observation space dimensions
# =========================================

print("\n--- Observation Spaces ---")

assert env.feature_state_dim == 122

assert env.augmentation_state_dim == 9

for agent in ["feature_agent", "augmentation_agent"]:

    space = env.observation_space[agent]

    assert np.all(space.low == 0.0)

    assert np.all(space.high == 1.0)

    assert space.dtype == np.float32

print("Feature state dimension:", env.feature_state_dim)

print("Augmentation state dimension:", env.augmentation_state_dim)

print("Observation spaces passed!")


# =========================================
# 7. Action decoding
# =========================================

print("\n--- Action Decoding ---")

target_class, method, amount = (
    env._decode_augmentation_action(7)
)

assert target_class == 0

assert method == "ROS"

assert amount == 12

assert env._decode_augmentation_action(24) is None

try:

    env._decode_augmentation_action(25)

except ValueError:

    print("Invalid action ID rejected!")

else:

    raise AssertionError("Invalid action accepted")

print("Action decoding passed!")


# =========================================
# 8. Initial action masks
# =========================================

print("\n--- Initial Action Masks ---")

masks = env._get_action_masks()

assert masks["feature_agent"].dtype == bool

assert masks["augmentation_agent"].dtype == bool

assert masks["feature_agent"].sum() == 31

# Class 0 has budget 115, so all 4 methods x 3 amounts (actions 0-11)
# are valid with the full toolbox; class 1 has zero budget (masked).

assert np.array_equal(
    np.where(masks["augmentation_agent"])[0],
    list(range(12)) + [24]
)

assert masks["feature_agent"][-1]

assert masks["augmentation_agent"][-1]

print("Valid feature actions:", masks["feature_agent"].sum())

print(
    "Valid augmentation actions:",
    masks["augmentation_agent"].sum()
)

print("Initial action masks passed!")


# =========================================
# 9. Minimum feature constraint
# =========================================

print("\n--- Minimum Feature Constraint ---")

env.feature_mask[:] = False

env.feature_mask[:2] = True

feature_mask = env._get_feature_action_mask()

assert not feature_mask[0]

assert not feature_mask[1]

assert feature_mask[2]

assert feature_mask[-1]

env.feature_mask[:] = True

print("Minimum feature constraint passed!")


# =========================================
# 10. Class budget constraint
# =========================================

print("\n--- Class Budget Constraint ---")

original_budgets = env.remaining_class_budgets.copy()

env.remaining_class_budgets[0] = 0

augmentation_mask = env._get_augmentation_action_mask()

assert augmentation_mask.sum() == 1

assert augmentation_mask[-1]

env.remaining_class_budgets = original_budgets

print("Class budget constraint passed!")


# =========================================
# 11. Exhausted global budget
# =========================================

print("\n--- Exhausted Budget ---")

env.remaining_budget = 0

augmentation_mask = env._get_augmentation_action_mask()

assert augmentation_mask.sum() == 1

assert augmentation_mask[-1]

env.remaining_budget = env.total_budget

print("Exhausted budget constraint passed!")


# =========================================
# 12. Small remaining budget
# =========================================

print("\n--- Small Remaining Budget ---")

env.remaining_budget = 2

env.remaining_class_budgets[0] = 2

effective_amount = env._get_effective_amount(
    target_class=0,
    nominal_amount=12
)

assert effective_amount == 2

augmentation_mask = env._get_augmentation_action_mask()

assert augmentation_mask[7]

env.remaining_budget = env.total_budget

env.remaining_class_budgets = env.class_budgets.copy()

print("Small remaining budget passed!")


# =========================================
# 13. Step before reset
# =========================================

print("\n--- Step Before Reset ---")

try:

    env.step({

        "feature_agent": 30,

        "augmentation_agent": 24

    })

except RuntimeError:

    print("Step before reset rejected!")

else:

    raise AssertionError("Step before reset accepted")


# =========================================
# 14. Reset environment
# =========================================

print("\n--- Reset Function ---")

states, info = env.reset(seed=42)

assert env.current_step == 0

assert env.no_improvement_steps == 0

assert env.total_synthetic_samples == 0

assert env.feature_mask.sum() == env.n_features

assert env.remaining_budget == env.total_budget

assert env.previous_f1 == env.current_f1

assert env.best_f1 == env.current_f1

assert not env.terminated

assert not env.truncated

assert env.observation_space.contains(states)

assert info["samples_added"] == 0

assert info["synthetic_count"] == 0

assert info["termination_reason"] is None

print("Initial Macro-F1:", env.initial_f1)

print("Reset function passed!")


# =========================================
# 15. Random Forest training
# =========================================

print("\n--- Random Forest Training ---")

assert env.model.n_estimators == 50

assert env.model.n_features_in_ == 30

assert 0 <= env.current_f1 <= 1

assert len(env.per_class_f1) == env.n_classes

assert env.y_pred.shape == (len(y_val),)

assert env.y_prob.shape == (
    len(y_val),
    env.n_classes
)

assert np.allclose(
    env.y_prob.sum(axis=1),
    1.0
)

assert env.training_time >= 0

print("Macro-F1:", env.current_f1)

print("Per-class F1:", env.per_class_f1)

print("Random Forest training passed!")


# =========================================
# 16. Observation compatibility
# =========================================

print("\n--- Observation Compatibility ---")

assert states["feature_agent"].shape == (122,)

assert states["augmentation_agent"].shape == (9,)

for agent in states:

    assert states[agent].dtype == np.float32

    assert np.all(np.isfinite(states[agent]))

    assert np.all(states[agent] >= 0)

    assert np.all(states[agent] <= 1)

print("Observation compatibility passed!")


# =========================================
# 17. Joint action execution
# =========================================

print("\n--- Joint Action Execution ---")

original_X = env.X_train_original.copy()

original_y = env.y_train_original.copy()

original_X_val = env.X_val.copy()

original_y_val = env.y_val.copy()

old_f1 = env.current_f1

actions = {

    "feature_agent": 0,

    "augmentation_agent": 7

}

next_states, reward, terminated, truncated, info = (
    env.step(actions)
)

assert env.current_step == 1

assert env.feature_mask.sum() == 29

assert len(env.y_train) == 467

assert env.X_train.shape == (467, 30)

assert env.model.n_features_in_ == 29

assert env.remaining_budget == 103

assert env.remaining_class_budgets[0] == 103

assert env.total_synthetic_samples == 12

assert info["samples_added"] == 12

assert info["synthetic_count"] == 12

assert info["nominal_amount"] == 12

assert info["effective_amount"] == 12

assert info["target_class"] == 0

assert info["augmentation_method"] == "ROS"

assert np.sum(env.y_train == 0) == 182

assert np.sum(env.y_train == 1) == 285

assert np.isfinite(reward)

assert env.observation_space.contains(next_states)

assert not terminated

assert not truncated

print("Selected features:", info["selected_features"])

print("Added samples:", info["samples_added"])

print("Remaining budget:", info["remaining_budget"])

print("Previous F1:", old_f1)

print("Current F1:", info["macro_f1"])

print("Shared reward:", reward)

print("Joint action execution passed!")


# =========================================
# 18. Original data protection
# =========================================

print("\n--- Original Data Protection ---")

assert np.array_equal(
    env.X_train_original,
    original_X
)

assert np.array_equal(
    env.y_train_original,
    original_y
)

assert np.array_equal(
    env.X_val,
    original_X_val
)

assert np.array_equal(
    env.y_val,
    original_y_val
)

assert not env.X_train_original.flags.writeable

assert not env.y_train_original.flags.writeable

assert not env.X_val.flags.writeable

assert not env.y_val.flags.writeable

print("Original data protection passed!")


# =========================================
# 19. Independent info snapshots
# =========================================

print("\n--- Independent Info Snapshots ---")

assert not np.shares_memory(
    info["feature_mask"],
    env.feature_mask
)

assert not np.shares_memory(
    info["per_class_f1"],
    env.per_class_f1
)

assert not np.shares_memory(
    info["class_remaining_budgets"],
    env.remaining_class_budgets
)

info["feature_mask"][:] = False

assert env.feature_mask.sum() == 29

print("Independent info snapshots passed!")


# =========================================
# 20. Restore excluded feature
# =========================================

print("\n--- Feature Restoration ---")

next_states, reward, terminated, truncated, info = (
    env.step({

        "feature_agent": 0,

        "augmentation_agent": 24

    })
)

assert env.feature_mask.sum() == 30

assert env.model.n_features_in_ == 30

assert env.X_train.shape == (467, 30)

assert env.remaining_budget == 103

assert info["samples_added"] == 0

print("Feature restoration passed!")


# =========================================
# 21. Reject invalid joint actions
# =========================================

print("\n--- Invalid Joint Action ---")

old_feature_mask = env.feature_mask.copy()

old_X_train = env.X_train.copy()

old_y_train = env.y_train.copy()

old_budget = env.remaining_budget

old_step = env.current_step

try:

    env.step({

        "feature_agent": 1,

        "augmentation_agent": 19

    })

except ValueError:

    print("Invalid joint action rejected!")

else:

    raise AssertionError("Invalid joint action accepted")

assert np.array_equal(
    env.feature_mask,
    old_feature_mask
)

assert np.array_equal(
    env.X_train,
    old_X_train
)

assert np.array_equal(
    env.y_train,
    old_y_train
)

assert env.remaining_budget == old_budget

assert env.current_step == old_step

print("Environment remained unchanged!")


# =========================================
# 22. Unsupported method masking
# =========================================

print("\n--- Masked Augmentation Action ---")

env.reset(seed=42)

# Action 12 = class 1 / SMOTE / 5%. Class 1 is the majority class with zero
# budget, so the effective amount is 0 and the action is masked.
# (Before the full toolbox this section used action 0, which was masked
# only because SMOTE was not implemented yet.)

assert not env._get_augmentation_action_mask()[12]

try:

    env.step({

        "feature_agent": 0,

        "augmentation_agent": 12

    })

except ValueError:

    print("Masked action rejected!")

else:

    raise AssertionError("Unavailable method accepted")

assert env.current_step == 0

assert env.feature_mask.sum() == 30

assert env.remaining_budget == 115

print("Masked augmentation action passed!")


# =========================================
# 23. Environment restoration
# =========================================

print("\n--- Environment Restoration ---")

env.step({

    "feature_agent": 0,

    "augmentation_agent": 7

})

states, info = env.reset(seed=42)

assert np.array_equal(
    env.X_train,
    env.X_train_original
)

assert np.array_equal(
    env.y_train,
    env.y_train_original
)

assert np.array_equal(
    env.remaining_class_budgets,
    env.class_budgets
)

assert env.feature_mask.sum() == env.n_features

assert env.total_synthetic_samples == 0

assert env.current_step == 0

assert env.remaining_budget == 115

assert env.observation_space.contains(states)

print("Environment restoration passed!")


# =========================================
# 24. No-improvement termination
# =========================================

print("\n--- Episode Termination ---")

env.reset(seed=42)

for i in range(env.patience):

    _, reward, terminated, truncated, info = (
        env.step({

            "feature_agent": env.n_features,

            "augmentation_agent":
                env.n_augmentation_actions - 1

        })
    )

    print(
        "Step:", info["step"],
        "Terminated:", terminated
    )

    if i < env.patience - 1:

        assert not terminated

assert terminated

assert not truncated

assert info["termination_reason"] == "no_improvement"

print("Episode termination passed!")


# =========================================
# 25. Reject step after termination
# =========================================

print("\n--- Finished Episode ---")

try:

    env.step({

        "feature_agent": 30,

        "augmentation_agent": 24

    })

except RuntimeError:

    print("Step after termination rejected!")

else:

    raise AssertionError("Finished episode accepted action")


# =========================================
# 26. Maximum steps truncation
# =========================================

print("\n--- Maximum Steps ---")

env.reset(seed=42)

original_max_steps = env.max_steps

original_patience = env.patience

env.max_steps = 2

env.patience = 10

for i in range(2):

    _, reward, terminated, truncated, info = (
        env.step({

            "feature_agent": 30,

            "augmentation_agent": 24

        })
    )

assert truncated

assert not terminated

assert info["termination_reason"] == "max_steps"

env.max_steps = original_max_steps

env.patience = original_patience

print("Maximum steps constraint passed!")


# =========================================
# 27. Termination priority
# =========================================

print("\n--- Termination Priority ---")

env.reset(seed=42)

env.max_steps = 1

env.patience = 1

_, reward, terminated, truncated, info = (
    env.step({

        "feature_agent": 30,

        "augmentation_agent": 24

    })
)

assert terminated

assert not truncated

assert info["termination_reason"] == "no_improvement"

env.max_steps = original_max_steps

env.patience = original_patience

print("Termination priority passed!")


# =========================================
# 28. Light mode
# =========================================

print("\n--- Light Mode ---")

light_env = FeatureAugmentationEnv(

    X_train,

    y_train,

    X_val,

    y_val,

    light_mode=True

)

states, info = light_env.reset(seed=42)

assert light_env.n_estimators == 10

assert light_env.max_steps == 5

assert light_env.patience == 3

assert light_env.model.n_estimators == 10

assert light_env.observation_space.contains(states)

print("Light mode passed!")


# =========================================
# 29. Balanced dataset
# =========================================

print("\n--- Balanced Dataset ---")

class_0 = np.where(y_train == 0)[0]

class_1 = np.where(y_train == 1)[0]

min_count = min(
    len(class_0),
    len(class_1)
)

balanced_indices = np.concatenate([

    class_0[:min_count],

    class_1[:min_count]

])

balanced_env = FeatureAugmentationEnv(

    X_train[balanced_indices],

    y_train[balanced_indices],

    X_val,

    y_val,

    light_mode=True

)

states, info = balanced_env.reset(seed=42)

assert balanced_env.total_budget == 0

assert balanced_env.remaining_budget == 0

assert info["action_masks"]["augmentation_agent"].sum() == 1

assert info["action_masks"]["augmentation_agent"][-1]

# Feature selection remains available.

_, reward, terminated, truncated, info = (
    balanced_env.step({

        "feature_agent": 0,

        "augmentation_agent":
            balanced_env.n_augmentation_actions - 1

    })
)

assert balanced_env.feature_mask.sum() == 29

assert balanced_env.remaining_budget == 0

print("Balanced dataset passed!")


# =========================================
# 30. Ceiling budget rounding
# =========================================

print("\n--- Ceiling Budget Rounding ---")

rounding_X = np.arange(
    14,
    dtype=float
).reshape(7, 2)

rounding_y = np.array([
    0, 0, 0, 1, 1, 1, 1
])

rounding_env = FeatureAugmentationEnv(

    rounding_X,

    rounding_y,

    rounding_X,

    rounding_y,

    light_mode=True

)

assert rounding_env.total_budget == 1

assert rounding_env.augmentation_amounts == [1, 1, 1]

# Verify rounding when ceil and round differ.

rounding_X = np.arange(
    28,
    dtype=float
).reshape(14, 2)

rounding_y = np.array(
    [0, 0] + [1] * 12
)

rounding_env = FeatureAugmentationEnv(

    rounding_X,

    rounding_y,

    rounding_X,

    rounding_y,

    light_mode=True

)

assert rounding_env.total_budget == 10

assert rounding_env.augmentation_amounts == [1, 1, 2]

# Budget of 21: 5% = 1.05, rounded upward to 2.

rounding_X = np.arange(
    50,
    dtype=float
).reshape(25, 2)

rounding_y = np.array(
    [0, 0] + [1] * 23
)

rounding_env = FeatureAugmentationEnv(

    rounding_X,

    rounding_y,

    rounding_X,

    rounding_y,

    light_mode=True

)

assert rounding_env.total_budget == 21

assert rounding_env.augmentation_amounts == [2, 3, 5]

print("Ceiling budget rounding passed!")


# =========================================
# 31. Input validation
# =========================================

print("\n--- Input Validation ---")

invalid_X = X_train.copy()

invalid_X[0, 0] = np.nan

invalid_cases = [

    (
        invalid_X,
        y_train,
        X_val,
        y_val
    ),

    (
        X_train,
        y_train[:-1],
        X_val,
        y_val
    ),

    (
        X_train,
        y_train,
        X_val[:, :-1],
        y_val
    ),

    (
        X_train,
        y_train.astype(float),
        X_val,
        y_val
    ),

    (
        X_train,
        y_train + 1,
        X_val,
        y_val + 1
    )

]

for invalid_case in invalid_cases:

    try:

        FeatureAugmentationEnv(*invalid_case)

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Invalid input data accepted"
        )

print("Input validation passed!")


# =========================================
# Final test results
# =========================================

print("\n=========================================")

