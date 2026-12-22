"""RL algorithms (DQN, QMIX, and PPO) and their experience buffers."""

from src.algorithms.no_xai import (
    NoXAILearnerAdapter,
    no_xai_state_dims,
    strip_xai_from_state,
)
from src.algorithms.replay_buffer import JointReplayBuffer, ReplayBuffer
from src.algorithms.rollout_buffer import RolloutBuffer, compute_gae

__all__ = [
    "NoXAILearnerAdapter",
    "no_xai_state_dims",
    "strip_xai_from_state",
    "ReplayBuffer",
    "JointReplayBuffer",
    "RolloutBuffer",
    "compute_gae",
]

try:  # optional when torch is not installed
    from src.algorithms.dqn import DQNConfig, DQNLearner, QNetwork
    from src.algorithms.ppo import ActorCritic, PPOConfig, PPOLearner
    from src.algorithms.qmix import (
        QMIXConfig,
        QMIXLearner,
        QMIXMixingNetwork,
        QMixer,
    )

    __all__ += [
        "DQNConfig",
        "DQNLearner",
        "QNetwork",
        "QMIXConfig",
        "QMIXLearner",
        "QMIXMixingNetwork",
        "QMixer",
        "PPOConfig",
        "PPOLearner",
        "ActorCritic",
    ]
except ImportError:
    pass
