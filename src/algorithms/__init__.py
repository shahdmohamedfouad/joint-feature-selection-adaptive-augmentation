"""RL algorithms (DQN and PPO) and their experience buffers."""

from src.algorithms.replay_buffer import ReplayBuffer
from src.algorithms.rollout_buffer import RolloutBuffer, compute_gae

__all__ = [
    "ReplayBuffer",
    "RolloutBuffer",
    "compute_gae",
]

try:  # optional when torch is not installed
    from src.algorithms.dqn import DQNConfig, DQNLearner, QNetwork
    from src.algorithms.ppo import ActorCritic, PPOConfig, PPOLearner

    __all__ += [
        "DQNConfig",
        "DQNLearner",
        "QNetwork",
        "PPOConfig",
        "PPOLearner",
        "ActorCritic",
    ]
except ImportError:
    pass
