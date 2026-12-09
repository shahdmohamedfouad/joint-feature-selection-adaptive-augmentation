# System Architecture

The following diagrams describe the target integrated Phase 2 system. Technical contracts and configuration values are defined in [SPEC.md](SPEC.md).

## 1. Component Architecture

```mermaid
flowchart TD
    A[Input datasets] --> B[Data preparation]
    B --> C[Training data]
    B --> D[Validation data]
    B --> E[Held-out test data]
    C --> F[Shared Gymnasium environment]
    D --> F
    F --> G[State construction and masks]
    G --> H[Feature selection agent]
    G --> I[Data augmentation agent]
    H --> J[Joint action]
    I --> J
    J --> F
    F --> K[Feature mask and augmentation toolbox]
    K --> L[Random Forest]
    D --> L
    L --> M[Validation metrics]
    M --> N[Shared reward]
    L --> O[XAI module]
    M --> O
    O --> G
    N --> P[Shared training loop]
    P --> H
    P --> I
    F --> Q[Decision logs and results]
    P --> Q
    O --> Q
    Q --> R[Final evaluation]
    E --> R
```

| Component | Responsibility |
|---|---|
| Data preparation | Produce consistent train, validation and test splits. |
| Environment | Coordinate joint actions, feature masks, budgets, classifier training and episode lifecycle. |
| State and XAI | Convert classifier feedback and explanations into agent observations. |
| Augmentation toolbox | Generate full-width training rows using the selected method. |
| Reward module | Score the joint decision using validation improvement and penalties. |
| Training infrastructure | Coordinate independent agent updates for DQN or PPO. |
| Logging and evaluation | Store transitions, model artifacts and experimental comparisons. |

## 2. Episode Interaction

```mermaid
flowchart TD
    A[Reset and fit baseline classifier] --> B[Get observations and action masks]
    B --> C[Both agents select actions]
    C --> D[Validate joint action]
    D --> E[Update feature mask and append samples]
    E --> F[Retrain Random Forest and evaluate validation data]
    F --> G[Calculate shared reward]
    F --> H[Refresh XAI when required]
    G --> I[Return transition and next observations]
    H --> I
    I --> J[Update both agents and log transition]
    J --> K{Episode finished?}
    K -->|No| B
    K -->|Yes| L[Complete updates and save episode summary]
```

## 3. Design Principles

- **Data isolation:** only training data is augmented; validation drives learning feedback, and test data is isolated until final evaluation.
- **Reversible selection:** feature masks restrict classifier inputs without deleting original columns.
- **Modularity:** components communicate through the contracts in `SPEC.md`; the training loop does not implement algorithm-specific optimization.
- **Reproducibility:** configurations, seeds, logs and model artifacts are retained.

## 4. Implementation Status

The core environment, feature masking, adaptive budget, Random Forest, reset/step behavior and basic action masking are implemented and have passed the core environment tests. ROS, performance-delta reward and preliminary state construction support component testing. The full augmentation toolbox, final reward, XAI, DQN/PPO, logging and evaluation are required for the target integrated system.
