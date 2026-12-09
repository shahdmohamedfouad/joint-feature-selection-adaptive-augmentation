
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
