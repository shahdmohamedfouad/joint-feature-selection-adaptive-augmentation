# Joint Feature Selection and Adaptive Data Augmentation Using Multi-Agent Reinforcement Learning

\<p align="center">   \<strong>An intelligent framework for handling imbalanced, high-dimensional, and small-scale classification datasets.\</strong> \</p>

---

## 📌 Overview

Machine Learning models often struggle with datasets that contain a large number of features, limited training samples, and imbalanced class distributions.

Traditional approaches usually handle feature selection and data augmentation independently. However, these two processes are strongly interconnected: selecting relevant features can improve data quality, while adaptive augmentation can help models learn better representations of underrepresented classes.

This project proposes a **Multi-Agent Reinforcement Learning (MARL) framework** in which two cooperative agents jointly optimize feature selection and adaptive data augmentation.

The framework aims to improve classification performance while reducing feature dimensionality, controlling synthetic data quality, and minimizing computational overhead.

## 🎯 Project Objectives

- Improve classification performance on imbalanced datasets.
- Reduce dimensionality by identifying informative features.
- Adaptively generate synthetic samples for underrepresented classes.
- Coordinate feature selection and data augmentation through cooperative agents.
- Apply Explainable AI (XAI) to interpret agent decisions.
- Compare different Reinforcement Learning algorithms and traditional machine learning baselines.

## 🧠 Proposed Framework

The proposed system consists of two cooperative agents operating within a shared learning environment.

### 1. Feature Selection Agent

Responsible for dynamically optimizing the feature subset.

**Main actions:**

- Keep selected features.
- Remove irrelevant or redundant features.
- Restore previously removed features when beneficial.

**State information:**

- Current feature-selection mask.
- Feature importance scores.
- Feature correlations.
- Validation performance across classes.

### 2. Adaptive Data Augmentation Agent

Responsible for improving the representation of minority classes through adaptive synthetic sample generation.

**Main actions:**

- Select the target minority class.
- Choose an augmentation strategy.
- Determine the number of synthetic samples.
- Adapt augmentation decisions according to model performance.

**Candidate augmentation strategies:**

- SMOTE
- ADASYN
- Gaussian Noise
- Latent-Space Sampling

### 3. Cooperative Learning Environment

Both agents interact with a shared environment and receive feedback based on their combined contribution to classification performance.

The proposed reward function considers:

- Macro F1-score improvement.
- G-Mean improvement.
- Feature reduction.
- Synthetic sample quality.
- Computational cost.

## 🏗️ System Architecture

```text
             Input Dataset
                   |
                   v
          Data Preprocessing
                   |
                   v
          Joint RL Environment
                   |
          +--------+--------+
          |                 |
          v                 v
   Feature Selection   Augmentation
       Agent              Agent
          |                 |
          v                 v
    Feature Mask       Synthetic Samples
          |                 |
          +--------+--------+
                   |
                   v
             Classifier
                   |
                   v
          Validation Metrics
                   |
                   v
            Shared Reward
                   |
                   v
         Agents Update Policies
                   |
                   v
           Explainable AI
             (SHAP / LIME)
```

## ⚙️ Reinforcement Learning Approaches

The project investigates different RL approaches for optimizing the agents' decisions.

| Algorithm | Purpose                       |
| --------- | ----------------------------- |
| DQN       | Value-based decision learning |
| PPO       | Policy-based optimization     |

The experimental design will investigate independent agent learning and cooperative coordination strategies.

## 🔍 Explainable AI (XAI)

Explainability is an important part of the proposed framework.

The project plans to integrate:

- **SHAP:** To understand feature contributions and their impact on model predictions.
- **LIME:** To explain individual predictions through local interpretable approximations.

These methods will help analyze model behavior and provide insights into the decisions made throughout the optimization process.

## 📊 Evaluation Metrics

The framework will be evaluated using classification, dimensionality reduction, and computational efficiency metrics.

| Category                 | Metrics                                 |
| ------------------------ | --------------------------------------- |
| Classification           | Macro F1-score, Balanced Accuracy       |
| Imbalanced Learning      | G-Mean, PR-AUC                          |
| Feature Selection        | Number of Selected Features             |
| Data Augmentation        | Number and Quality of Synthetic Samples |
| Computational Efficiency | Training Time, Execution Cost           |

Experiments will use repeated stratified cross-validation to improve evaluation reliability.

## 🧪 Baseline Methods

The proposed framework will be compared against traditional approaches, including:

- No augmentation.
- Random Oversampling.
- SMOTE.
- ADASYN.
- Mutual Information (MI).
- Recursive Feature Elimination (RFE).
- Sequential Feature Selection followed by Data Augmentation.

## 📁 Project Structure

```text
joint-feature-selection-adaptive-augmentation/
│
├── configs/                 # Experiment and agent configurations
│
├── data/
│   ├── raw/                 # Original datasets
│   ├── interim/             # Intermediate data
│   ├── processed/           # Preprocessed datasets
│   └── external/            # External resources
│
├── notebooks/               # Exploration and experiments
│
├── src/
│   ├── agents/              # RL agents
│   ├── algorithms/          # DQN and PPO
│   ├── augmentation/        # Augmentation strategies
│   ├── environment/         # Joint RL environment
│   ├── evaluation/          # Evaluation and baselines
│   ├── experiments/         # Experiment execution
│   ├── feature_selection/   # Feature selection methods
│   ├── models/              # Classification models
│   ├── utils/               # Utilities
│   ├── visualization/       # Visualization tools
│   └── xai/                 # SHAP and LIME explainability
│
├── tests/                   # Unit tests
├── scripts/                 # Execution scripts
├── docs/                    # Documentation and reports
├── results/                 # Experimental results
├── logs/                    # Execution logs
│
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/shahdmohamedfouad/joint-feature-selection-adaptive-augmentation.git

cd joint-feature-selection-adaptive-augmentation
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

### 4. Run the Project

The training and experiment scripts are part of the project structure and will be documented here as their implementations become available.

## 🔒 Data Leakage Prevention

To ensure reliable experimental results, the project follows strict data leakage prevention practices:

1. Split the dataset before applying feature selection or augmentation.
2. Fit preprocessing and feature selection only on training data.
3. Apply augmentation only to training data.
4. Use validation data to evaluate agent decisions and calculate rewards.
5. Keep the test set isolated until final evaluation.

## 📈 Expected Outcomes

The proposed framework aims to:

- Achieve better classification performance on imbalanced datasets.
- Discover compact and informative feature subsets.
- Adapt augmentation strategies according to minority-class learning difficulties.
- Improve coordination between feature selection and data augmentation.
- Provide interpretable insights into the optimization process.

These outcomes will be validated through experimental comparisons and ablation studies.

## 🛠️ Technologies

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn, XGBoost
- **Deep Learning:** PyTorch
- **Reinforcement Learning:** Stable-Baselines3, Gymnasium
- **Imbalanced Learning:** Imbalanced-learn
- **Explainable AI:** SHAP, LIME
- **Data Processing:** NumPy, Pandas, SciPy
- **Visualization:** Matplotlib, Seaborn

## 📌 Project Status

\<em>Currently under development.\</em>

The repository contains the initial project structure and planned framework components. Agent implementation, training, integration, and experimental evaluation are ongoing development tasks.

## 👩‍💻 Contributors

Developed as an academic research project.

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
