
# =========================================
# Project Configuration
# Phase 2 - Core Environment
# =========================================


# 1. Random Forest Configuration

N_ESTIMATORS = 50


# 2. Feature Selection Configuration

MIN_FEATURES = 2


# 3. Data Augmentation Configuration

AUGMENTATION_METHODS = [
    "SMOTE",
    "ADASYN",
    "ROS",
    "Gaussian"
]

AUGMENTATION_RATIOS = [
    0.05,
    0.10,
    0.20
]


# 4. Episode Configuration

MAX_STEPS = 20

PATIENCE = 5

MIN_IMPROVEMENT = 0.0001


# 5. Reproducibility Configuration

RANDOM_SEED = 42


# 6. Light Mode Configuration

LIGHT_N_ESTIMATORS = 10

LIGHT_MAX_STEPS = 5

LIGHT_PATIENCE = 3

# 7. Reward Configuration (Member 5, see src/environment/reward.py)
#
# reward = delta Macro-F1
#          - feature    * selected_features / total_features
#          - sample     * synthetic_count / initial_budget
#          - redundancy * redundancy_score
#          - time       * min(training_time / REWARD_TIME_SCALE, 1)
#
# "final": full reward (experiments)
# "performance_delta": delta Macro-F1 only (core tests)

REWARD_MODE = "final"

# Per-step weights; summed over a 20-step episode the penalties stay
# small compared with the F1 improvement (see reward.py docstring).

REWARD_WEIGHTS = {
    "feature": 0.001,
    "sample": 0.001,
    "redundancy": 0.001,
    "time": 0.0
}

REWARD_TIME_SCALE = 1.0
