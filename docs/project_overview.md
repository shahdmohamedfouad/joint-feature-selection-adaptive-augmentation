# Project Overview

**Joint Feature Selection and Adaptive Data Augmentation using Multi-Agent Reinforcement Learning and Explainable AI**

## Problem Statement

Redundant features and imbalanced class distributions can reduce classification effectiveness and increase computational cost. Conventional feature selection and oversampling are often applied separately using fixed strategies, without adapting their decisions to classifier performance.

## Proposed Solution

The project proposes two cooperative reinforcement learning agents operating in a shared Gymnasium environment. The Feature Selection Agent selects or restores features, while the Data Augmentation Agent chooses a target class, augmentation method and sample count within a limited budget. A Random Forest classifier evaluates their joint decisions on validation data. Both agents receive a shared reward that balances performance improvement against feature, sample, redundancy and runtime costs.

SHAP provides feature importance information for decision-making, while LIME supports investigation of individual misclassified samples. Explanations are linked to actual agent decisions rather than treated as direct explanations of the RL policy.

## Objectives

- Identify informative feature subsets and reduce unnecessary features.
- Improve classification performance on imbalanced data through adaptive augmentation.
- Control additional sample counts and computational costs.
- Support interpretable decisions and reproducible experiments.
- Compare cooperative DQN and PPO configurations with conventional baselines.

## Phase 2 Scope

The target prototype uses Wisconsin Diagnostic Breast Cancer and Pima Indians Diabetes datasets, independent DQN or PPO learners for both agents, and four augmentation methods: SMOTE, ADASYN, ROS and Gaussian augmentation. Evaluation considers classification quality, learning behavior, feature reduction and augmentation cost using held-out test data for final classification assessment.

## Expected Outcomes

The framework is intended to identify useful feature subsets and effective augmentation strategies while limiting unnecessary resource use. Whether it improves performance over conventional approaches must be established experimentally; improvements are not assumed.

See [SPEC.md](SPEC.md) for technical requirements and [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) for the system design.
