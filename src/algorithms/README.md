# RL Algorithms (`src/algorithms/`)

This package contains the independent-learner reinforcement learning algorithms used to drive the **Feature Selection Agent** and **Augmentation Agent** in the joint environment (`src/environment/joint_environment.py`).

Both algorithms implement the shared learner contract from `docs/spec.md` (Section 8) so `AgentTeam` (`src/agents/team.py`) can swap between them without changing the environment or training loop:

- `select_action(state, action_mask, *, explore=True) -> int`
- `observe(state, action_mask, action, reward, next_state, next_action_mask, terminated, truncated) -> None`
- `end_episode() -> None`
- `save(path) -> None` / `load(path, name="agent")`

## Modules

| File | Description |
|---|---|
| `dqn.py` | **DQN** (`DQNLearner`, `DQNConfig`, `QNetwork`): online Q-network + frozen target network, Smooth L1 TD updates, linear $\varepsilon$-greedy exploration, strict action masking in both action selection and target Q-values, truncation bootstrapping, and optional Double DQN (`double_dqn=True`). |
| `replay_buffer.py` | **Experience Replay** (`ReplayBuffer`): NumPy-only fixed-capacity ring buffer storing `(state, mask, action, reward, next_state, next_mask, terminated, truncated)` with validation against masked actions and non-finite inputs. |
| `ppo.py` | **PPO** (`PPOLearner`, `PPOConfig`, `ActorCritic`): on-policy actor-critic with clipped surrogate objective, entropy regularization over valid actions, and logit `-1e9` masking. |
| `rollout_buffer.py` | **Rollout Buffer & GAE** (`RolloutBuffer`, `compute_gae`): NumPy-only on-policy trajectory buffer with episode-boundary-aware Generalized Advantage Estimation. |

## Running Algorithm Tests

```bash
# DQN unit + environment integration tests
python -m pytest tests/test_dqn.py -v

# PPO unit tests
python -m pytest tests/test_ppo.py -v
```
