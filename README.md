<div align="center">

# Joint Feature Selection and Adaptive Data Augmentation
### A Cooperative Multi-Agent Reinforcement Learning Framework with Explainable AI

*Learning **which features to keep** and **where to add which synthetic samples**, jointly, for imbalanced, high-dimensional, small-scale tabular classification.*

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DQN%20%7C%20PPO-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-Custom%20Env-0081A5)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-RL-green)
![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Status](https://img.shields.io/badge/Status-Phase%202%20(In%20Development)-informational)

</div>

---

## Table of Contents

1. [Overview](#1-overview)
2. [Motivation and Problem Statement](#2-motivation-and-problem-statement)
3. [Key Contributions and Objectives](#3-key-contributions-and-objectives)
4. [System Architecture](#4-system-architecture)
5. [Problem Formulation (Cooperative Markov Game)](#5-problem-formulation-cooperative-markov-game)
6. [Agents](#6-agents)
7. [Reward Function](#7-reward-function)
8. [Reinforcement Learning Algorithms](#8-reinforcement-learning-algorithms)
9. [Explainable AI (XAI)](#9-explainable-ai-xai)
10. [Datasets](#10-datasets)
11. [Baselines](#11-baselines)
12. [Evaluation Protocol and Metrics](#12-evaluation-protocol-and-metrics)
13. [Ablation Studies](#13-ablation-studies)
14. [Data Leakage Prevention](#14-data-leakage-prevention)
15. [Repository Structure](#15-repository-structure)
16. [Getting Started](#16-getting-started)
17. [Usage](#17-usage)
18. [Configuration](#18-configuration)
19. [Results](#19-results)
20. [Project Roadmap and Status](#20-project-roadmap-and-status)
21. [Reproducibility](#21-reproducibility)
22. [Tech Stack](#22-tech-stack)
23. [Team](#23-team)
24. [References](#24-references)
25. [License](#25-license)

---

## 1. Overview

Real-world classification datasets in domains such as medical diagnosis, fraud detection, and intrusion detection are typically **imbalanced**, **high-dimensional**, and **small**. Two standard remedies exist:

| Remedy | What it does | Typical practice |
|---|---|---|
| **Feature selection** | Removes redundant or noisy features | Fixed filter score (top-*k*), RFE |
| **Data augmentation** | Creates synthetic samples for under-represented classes | Apply SMOTE to every minority class |

Both are normally applied **separately and with fixed rules**, although they strongly interact: the best features depend on which samples are available, and the best places to add samples depend on which features the model relies on.

This project formulates both decisions as **one sequential decision problem** solved by two cooperating RL agents that share a single environment, a base classifier, and a shared reward.

> **Research question:** *Can a learning agent jointly decide which features to keep and where to add which kind of synthetic samples, so that predictive performance rises while model complexity and data-generation cost fall?*

---

## 2. Motivation and Problem Statement

Static preprocessing pipelines have four main weaknesses:

1. **Decoupled decisions.** Feature selection and augmentation are optimized independently, ignoring their interaction.
2. **Uniform rules.** The same technique and amount are applied to every minority class, regardless of how hard that class actually is.
3. **Blindness to model failure.** Pipelines ignore *where* the classifier actually fails (weak classes, uncertain decision regions).
4. **Wasteful or harmful synthesis.** Redundant or noisy synthetic samples add computation cost and can hurt generalization.

Because the effect of a choice (dropping a feature, adding 200 samples to one class) is visible only **after retraining**, the feedback is **delayed and non-differentiable**, which is exactly the setting where reinforcement learning is well suited.

---

## 3. Key Contributions and Objectives

- **Joint decision-making.** Feature selection and data augmentation are modeled as a single sequential decision problem.
- **Adaptive augmentation.** The agent learns *where* (class / decision region), *how* (SMOTE, ADASYN, Gaussian noise, latent-space sampling) and *how much* to augment.
- **Compact models.** Reduce the number of input features without losing, and ideally improving, minority-class performance.
- **Multi-agent coordination.** Cooperative agents with a shared reward, compared against a single-agent formulation and independent learners.
- **Transparency.** XAI (SHAP, LIME) is used both **as part of the agents' state** and **to explain every decision** after training.
- **Rigorous evaluation.** Repeated stratified cross-validation, strong baselines, and ablations of each agent and each XAI signal.

---

## 4. System Architecture

```mermaid
flowchart TD
    A[Input Dataset] --> B[Preprocessing<br/>split · scale · encode]
    B --> C[Joint RL Environment<br/>Gymnasium]
    C --> D[Feature Selection Agent]
    C --> E[Augmentation Agent]
    D -->|feature mask| F[Environment Transition]
    E -->|synthetic samples| F
    F --> G[Classifier<br/>RF / XGBoost / MLP]
    G --> H[Validation Metrics<br/>macro-F1 · G-mean · per-class]
    H --> I[Shared Reward]
    I --> J[Policy Updates<br/>DQN / PPO / CTDE]
    J --> D
    J --> E
    G --> K[XAI Module<br/>SHAP · LIME · uncertainty]
    K -->|state features| C
    K --> L[Human-readable explanations<br/>of agent decisions]
```

**Step loop.** At each step both agents observe the state and act; the environment applies the feature mask and the augmentation action to the **training** set only; the classifier is retrained (or fine-tuned); a shared reward is computed on the **validation** set; XAI signals refresh the next state. An episode ends when the augmentation budget is exhausted or validation performance stops improving.

---

## 5. Problem Formulation (Cooperative Markov Game)

The task is modeled as a cooperative Markov game  $\mathcal{G} = \langle \mathcal{N}, \mathcal{S}, \{\mathcal{A}_i\}, P, R, \gamma \rangle$  with  $\mathcal{N} = \{\text{FS}, \text{AUG}\}$.

| Element | Definition |
|---|---|
| **Agents** | Feature Selection Agent (FS), Augmentation Agent (AUG) |
| **State** $s_t$ | Joint observation built from feature mask, importance/SHAP scores, correlations, class distribution, per-class validation metrics, uncertainty, remaining budget |
| **Actions** $a_t = (a^{FS}_t, a^{AUG}_t)$ | Feature-level and augmentation-level actions (see below) |
| **Transition** $P$ | Apply mask + augmentation to training data, retrain classifier, recompute metrics and XAI signals |
| **Reward** $R$ | Shared scalar reward computed on validation data (see [Section 7](#7-reward-function)) |
| **Termination** | Budget exhausted, or no validation improvement for *p* steps (patience) |

---

## 6. Agents

### 6.1 Feature Selection Agent

| | |
|---|---|
| **Role** | Dynamically optimize the feature subset, removing noise and redundancy while protecting minority-class performance |
| **Actions** | `KEEP` · `DROP(i)` · `RESTORE(i)` for feature *i* (or feature group) |
| **State** | Current binary feature mask · SHAP / importance scores · feature–feature correlation summary · per-class validation metrics |
| **Local objective** | Higher macro-F1 / G-mean with fewer features |

### 6.2 Adaptive Data Augmentation Agent

| | |
|---|---|
| **Role** | Decide *where*, *how*, and *how much* to augment based on where the model actually fails |
| **Actions** | Tuple of **(target class / region, method, amount level)** |
| **Methods** | `SMOTE` · `ADASYN` · `Gaussian Noise` · `Latent-Space Sampling` |
| **State** | Class distribution · per-class error and uncertainty · XAI-identified weak regions · remaining augmentation budget |
| **Local objective** | Improve minority-class recall/F1 with the fewest, highest-quality synthetic samples |

### 6.3 Agent Interaction

The two agents are **cooperative**: they act simultaneously, share the environment and the reward, and are therefore forced to coordinate. For example, the FS agent's choices change the feature space in which the AUG agent's synthetic samples are generated, and the AUG agent's samples change which features look important to the FS agent.

---

## 7. Reward Function

A shared reward balances performance gain against complexity and cost:

$$
R_t = \alpha\,\Delta F1_{macro} + \beta\,\Delta G_{mean} \;-\; \lambda_f \frac{|F_t|}{d} \;-\; \lambda_s \frac{N_{syn}}{N_{train}} \;-\; \lambda_q\,(1 - Q_{syn}) \;-\; \lambda_c\, C_t
$$

| Term | Meaning |
|---|---|
| $\Delta F1_{macro}$, $\Delta G_{mean}$ | Validation improvement over the previous step |
| $\lvert F_t \rvert / d$ | Fraction of features currently kept (feature-count penalty) |
| $N_{syn} / N_{train}$ | Synthetic-to-real ratio (generation-cost penalty) |
| $Q_{syn}$ | Synthetic sample quality (e.g., redundancy / outlier / overlap score) |
| $C_t$ | Normalized computation cost (retraining + generation time) |
| $\alpha, \beta, \lambda_*$ | Tunable coefficients set in `configs/` |

---

## 8. Reinforcement Learning Algorithms

| Algorithm | Family | Role in the project |
|---|---|---|
| **DQN** | Value-based | Learns Q-values over discrete feature and augmentation actions (replay buffer, target network, ε-greedy) |
| **PPO** | Policy-gradient / Actor-Critic | Learns a stochastic policy with clipped surrogate objective; stable on the delayed, noisy reward |

**Training paradigms**

- **Independent learners.** Each agent learns with its own DQN/PPO, treating the other as part of the environment.
- **Centralized Training, Decentralized Execution (CTDE).** Shared / centralized critic (MAPPO-style); QMIX-style value mixing is planned as an extension.
- **Single-agent baseline.** One agent with a combined action space, to quantify the benefit of the multi-agent decomposition.

The experiments compare the algorithms on cumulative reward, convergence speed, final classification metrics, and execution time.

---

## 9. Explainable AI (XAI)

XAI is used in **two roles**:

1. **As input to the agents (state signals).** SHAP/importance scores and per-class uncertainty maps reveal weak classes and under-represented decision regions.
2. **As post-hoc explanation of the agents' decisions.** Explains *why* features were removed or restored and *why* specific classes/regions received synthetic samples.

| Method | Scope | Used for |
|---|---|---|
| **SHAP** | Global + local | Feature contribution, per-class importance, before/after augmentation comparison, justification of drop/keep decisions |
| **LIME** | Local | Explaining individual predictions in regions that received synthetic samples |
| **Feature importance analysis** | Global | Tracking importance stability through the episode |
| **Uncertainty maps** | Region-level | Locating weak decision regions for the augmentation agent |

Outputs include summary plots, per-class importance plots, before/after augmentation explanations, and natural-language decision rationales saved to `results/`.

---

## 10. Datasets

Public tabular benchmarks with varying imbalance ratios and dimensionality:

| Dataset | Task | Characteristics |
|---|---|---|
| Credit Card Fraud | Binary | Extreme imbalance |
| Pima Indians Diabetes | Binary | Small, moderate imbalance |
| Breast Cancer Wisconsin | Binary | Higher-dimensional, small |
| Multi-class intrusion / health dataset | Multi-class | Multiple minority classes |

> Place raw files in `data/raw/`. Preprocessed splits are written to `data/processed/`. Dataset download instructions are provided in `data/README.md` *(to be added)*.

---

## 11. Baselines

| Category | Methods |
|---|---|
| Augmentation only | No augmentation · Random Oversampling · SMOTE · ADASYN |
| Feature selection only | Mutual Information (MI) · Recursive Feature Elimination (RFE) |
| Sequential pipelines | Feature selection → Data augmentation ("select then augment") |
| RL variants | Single-agent RL · Independent-learner MARL · Cooperative MARL (proposed) |

---

## 12. Evaluation Protocol and Metrics

Experiments use **repeated stratified k-fold cross-validation** with fixed seeds.

| Category | Metrics |
|---|---|
| Classification | Macro-F1, Balanced Accuracy |
| Imbalanced learning | G-Mean, AUC-PR |
| Feature selection | Number / ratio of selected features |
| Data augmentation | Number and quality of synthetic samples |
| RL behavior | Average cumulative reward, average episode length, convergence analysis, success rate |
| Efficiency | Training time, execution cost |

Results are reported as **mean ± std** across folds and repetitions, with statistical significance testing against baselines.

---

## 13. Ablation Studies

| Ablation | Question answered |
|---|---|
| Remove FS agent | Does adaptive feature selection matter? |
| Remove AUG agent | Does adaptive augmentation matter? |
| Joint vs. sequential | Is joint optimization better than select-then-augment? |
| Single-agent vs. multi-agent | Does the decomposition help? |
| Independent vs. CTDE | Does centralized training improve coordination? |
| Without XAI state signals | Do SHAP / uncertainty signals improve the policy? |
| Reward term ablations | Contribution of each penalty term |

---

## 14. Data Leakage Prevention

Strict protocol to guarantee trustworthy results:

- [x] Split the dataset **before** any feature selection or augmentation.
- [x] Fit preprocessing and feature selection **only on training data**.
- [x] Apply augmentation **only to training data**, never to validation or test.
- [x] Use the **validation set** for agent decisions and reward computation.
- [x] Keep the **test set isolated** until final evaluation.

---

## 15. Repository Structure

```text
joint-feature-selection-adaptive-augmentation/
│
├── configs/                 # Experiment, agent, and reward configurations (YAML)
│
├── data/
│   ├── raw/                 # Original datasets
│   ├── interim/             # Intermediate data
│   ├── processed/           # Preprocessed datasets and splits
│   └── external/            # External resources
│
├── notebooks/               # Exploration and experiments
│
├── src/
│   ├── agents/              # Feature Selection agent, Augmentation agent
│   ├── algorithms/          # DQN and PPO (and CTDE variants)
│   ├── augmentation/        # SMOTE, ADASYN, Gaussian noise, latent-space sampling
│   ├── environment/         # Joint Gymnasium environment, reward, state builder
│   ├── evaluation/          # Metrics, baselines, cross-validation
│   ├── experiments/         # Experiment runners and ablations
│   ├── feature_selection/   # MI, RFE, mask utilities
│   ├── models/              # Base classifiers (RF, XGBoost, MLP)
│   ├── utils/               # Seeding, logging, config loading
│   ├── visualization/       # Reward curves, comparison plots
│   └── xai/                 # SHAP, LIME, uncertainty, decision explanations
│
├── tests/                   # Unit tests
├── scripts/                 # Execution scripts
├── docs/                    # Documentation and reports
├── results/                 # Metrics, plots, explanations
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

---

## 16. Getting Started

### Prerequisites

- Python **3.10+**
- `git`
- (Optional) CUDA-capable GPU for faster PyTorch training

### 1. Clone the repository

```bash
git clone https://github.com/shahdmohamedfouad/joint-feature-selection-adaptive-augmentation.git
cd joint-feature-selection-adaptive-augmentation
```

### 2. Create a virtual environment

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# For development (tests, linting):
python -m pip install -r requirements-dev.txt
```

### 4. Configure environment

```bash
cp .env.example .env
```

---

## 17. Usage

Run all commands from the project root. See also [scripts/README.md](scripts/README.md) and [src/algorithms/README.md](src/algorithms/README.md).

**Train and evaluate the cooperative DQN agents**
```bash
# Fast smoke test (light mode)
python -m scripts.train_dqn --light --episodes 20 --datasets wdbc --seeds 42

# Full-mode training (WDBC + Diabetes, seeds 42, 43, 44)
python -m scripts.train_dqn --episodes 300 --datasets wdbc diabetes --seeds 42 43 44

# Evaluate checkpoints & generate summary/figures
python -m scripts.evaluate_dqn
python -m scripts.summarize_dqn
```

**Train and evaluate the cooperative PPO agents**
```bash
python -m scripts.train_ppo --light --episodes 20 --datasets wdbc --seeds 42
python -m scripts.train_ppo --episodes 300 --datasets wdbc diabetes --seeds 42 43 44
```

**Run baselines**
```bash
python -m scripts.run_baselines
```

**Run the XAI demo (Member 6)**
```bash
pip install -r requirements.txt
python scripts/run_xai_demo.py --dataset wdbc       # or --dataset diabetes, add --light for speed
```
Writes explained decisions to `logs/` and SHAP/LIME figures to `results/xai/`.

**Run tests**
```bash
python -m pytest tests/test_dqn.py -v
python -m pytest tests/ -v
```

---

## 18. Configuration

All experiments are controlled from `configs/`. Example:

```yaml
experiment:
  seed: 42
  dataset: pima
  cv: {folds: 5, repeats: 3}

classifier:
  name: random_forest        # random_forest | xgboost | mlp

environment:
  max_steps: 50
  augmentation_budget: 1000
  patience: 5

reward:
  alpha: 1.0                 # macro-F1 gain
  beta: 0.5                  # G-mean gain
  lambda_feature: 0.1
  lambda_synthetic: 0.1
  lambda_quality: 0.1
  lambda_cost: 0.05

agent:
  algorithm: ppo             # dqn | ppo
  paradigm: cooperative      # independent | cooperative | single
```

---

## 19. Results

> Results will be filled in as experiments complete. Tables below show the intended reporting format.

### 19.1 Classification performance (mean ± std)

| Method | Macro-F1 | Balanced Acc. | G-Mean | AUC-PR | #Features | #Synthetic |
|---|---|---|---|---|---|---|
| No augmentation | – | – | – | – | – | – |
| SMOTE | – | – | – | – | – | – |
| ADASYN | – | – | – | – | – | – |
| MI → SMOTE | – | – | – | – | – | – |
| RFE → SMOTE | – | – | – | – | – | – |
| Independent DQN | – | – | – | – | – | – |
| Independent PPO | – | – | – | – | – | – |
| **Cooperative (proposed)** | – | – | – | – | – | – |

### 19.2 RL algorithm comparison

| Algorithm | Avg. cumulative reward | Avg. episode length | Steps to converge | Exec. time |
|---|---|---|---|---|
| DQN | – | – | – | – |
| PPO | – | – | – | – |

### 19.3 Visualizations *(to be added)*

- Reward and convergence curves → `results/figures/`
- Feature-selection trajectories (mask over time)
- Augmentation decisions per class / method / amount
- SHAP summary plots before vs. after augmentation
- LIME explanations for samples in augmented regions

---

## 20. Project Roadmap and Status

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** | Project proposal, problem formulation, team information | ✅ Done |
| **Phase 2** | Prototype (≈50%): two agents, two RL techniques, two evaluation methods, two XAI methods, report, code, results, demo | 🚧 In progress |
| **Phase 3** | Final implementation, full experiments and ablations, final report, remaining deliverables | ⏳ Planned |

### Phase 2 checklist

- [ ] Joint Gymnasium environment (state, actions, shared reward)
- [ ] Feature Selection agent
- [ ] Augmentation agent (SMOTE, ADASYN, Gaussian noise, latent-space)
- [x] DQN implementation
- [ ] PPO implementation
- [ ] Evaluation: cumulative reward, convergence, execution time, F1 / G-mean
- [ ] XAI: SHAP integration
- [ ] XAI: LIME integration
- [ ] Baselines (no aug., ROS, SMOTE, ADASYN, MI, RFE, select-then-augment)
- [ ] Implementation report, experimental results, demo

### Phase 3 plan

- [ ] CTDE variants (MAPPO-style critic, QMIX extension)
- [ ] Full multi-dataset experiments with repeated stratified CV
- [ ] Complete ablation suite
- [ ] Hyperparameter and reward-weight tuning
- [ ] Final report and reproducibility package

---

## 21. Reproducibility

- Global seeding for NumPy, PyTorch, and Python `random` (`src/utils/seed.py`)
- Config-driven experiments; every run saves its resolved config alongside results
- Fixed CV splits stored in `data/processed/`
- Logs saved to `logs/`; checkpoints and metrics saved to `results/`
- Pinned dependencies in `requirements.txt`

---

## 22. Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Reinforcement Learning | Stable-Baselines3, Gymnasium |
| Imbalanced Learning | Imbalanced-learn |
| Explainable AI | SHAP, LIME |
| Data Processing | NumPy, Pandas, SciPy |
| Visualization | Matplotlib, Seaborn |

---

## 23. Team

| # | Name | Student ID |
|---|---|---|
| 1 | Sara Mohamed Abdelhamid | 931230133 |
| 2 | Sama Osama Mohamed Yunes | 931230144 |
| 3 | Shahd Mohamed Fouad | 931230154 |
| 4 | Fatema Tarek Ibn Ziad Mohamed Ahmed | 931230210 |
| 5 | Maryam Ayman Ali Ahmed | 931230297 |
| 6 | Shahd Mamdouh Mohamed Hassan | 931250532 |

*Developed as an academic project for the Reinforcement Learning course.*

---

## 24. References

1. Chawla, N. V. et al. **SMOTE: Synthetic Minority Over-sampling Technique.** JAIR, 2002.
2. He, H. et al. **ADASYN: Adaptive Synthetic Sampling Approach for Imbalanced Learning.** IJCNN, 2008.
3. Mnih, V. et al. **Human-level control through deep reinforcement learning (DQN).** Nature, 2015.
4. Schulman, J. et al. **Proximal Policy Optimization Algorithms.** arXiv:1707.06347, 2017.
5. Rashid, T. et al. **QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent RL.** ICML, 2018.
6. Yu, C. et al. **The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (MAPPO).** NeurIPS, 2022.
7. Lundberg, S. & Lee, S.-I. **A Unified Approach to Interpreting Model Predictions (SHAP).** NeurIPS, 2017.
8. Ribeiro, M. T. et al. **"Why Should I Trust You?": Explaining the Predictions of Any Classifier (LIME).** KDD, 2016.

---

## 25. License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.
