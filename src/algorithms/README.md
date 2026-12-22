# RL Algorithms (`src/algorithms/`)

This package contains the independent-learner and CTDE multi-agent reinforcement learning algorithms used to drive the **Feature Selection Agent** and **Augmentation Agent** in the joint environment (`src/environment/joint_environment.py`).

All learners plug into the shared learner contract from `docs/spec.md` (Section 8) so `AgentTeam` (`src/agents/team.py`) can swap between them without changing the environment or training loop:

- `select_action(state, action_mask, *, explore=True) -> int`
- `observe(state, action_mask, action, reward, next_state, next_action_mask, terminated, truncated) -> None`
- `end_episode() -> None`
- `save(path) -> None` / `load(path, name="agent")`

## Modules

| File | Description |
|---|---|
| `dqn.py` | **DQN** (`DQNLearner`, `DQNConfig`, `QNetwork`): online Q-network + target network (hard or Polyak soft updates), Smooth L1 TD updates, linear $\varepsilon$-greedy exploration, strict action masking in both action selection and target Q-values, truncation bootstrapping, and optional Double DQN (`double_dqn=True`). |
| `qmix.py` | **QMIX** (`QMIXLearner`, `QMIXConfig`, `QMIXMixingNetwork`, `QMixer`): CTDE value-factorization algorithm combining decentralized per-agent `QNetwork`s with a monotonic hypernetwork mixing network conditioned on the global state. |
| `no_xai.py` | **No-XAI-State Ablation** (`NoXAILearnerAdapter`, `no_xai_state_dims`, `strip_xai_from_state`): strips `shap` and `weak_region` blocks from agent observations for the Phase 3 No-XAI ablation. |
| `replay_buffer.py` | **Experience Replay** (`ReplayBuffer`, `JointReplayBuffer`): NumPy-only fixed-capacity ring buffers storing single-agent or synchronized two-agent transitions with validation against masked actions and non-finite inputs. |
| `ppo.py` | **PPO** (`PPOLearner`, `PPOConfig`, `ActorCritic`): on-policy actor-critic with clipped surrogate objective, entropy regularization over valid actions, and logit `-1e9` masking. |
| `rollout_buffer.py` | **Rollout Buffer & GAE** (`RolloutBuffer`, `compute_gae`): NumPy-only on-policy trajectory buffer with episode-boundary-aware Generalized Advantage Estimation. |

## Running Algorithm Tests

```bash
# DQN unit + environment integration tests
python -m pytest tests/test_dqn.py -v

# QMIX, mixing network & No-XAI ablation tests
python -m pytest tests/test_qmix.py -v

# PPO unit tests
python -m pytest tests/test_ppo.py -v
```
