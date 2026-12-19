"""Rollout buffer and GAE for PPO (NumPy only, no PyTorch needed).

One buffer belongs to ONE agent. It stores complete transitions in the order
they happened, including episode boundaries, so a single buffer can hold
several short episodes.

Per transition we store:
    state, action_mask, action, log_prob, value  (value of ``state``)
    reward                                       (the SHARED reward)
    next_value                                   (value of ``next_state``)
    terminated, truncated

Bootstrapping rule (spec section 8):
    * terminated      -> the future is worth 0
    * truncated only  -> bootstrap from V(next_state)   (time limit, not a real end)
    * neither         -> bootstrap from V(next_state)
The GAE recursion is cut at EVERY episode end (terminated or truncated), so
advantages never leak from one episode into the next.
"""

import numpy as np


def compute_gae(rewards, values, next_values, terminated, episode_end,
                gamma=0.99, gae_lambda=0.95):
    """Generalised Advantage Estimation over a stored sequence.

    Args:
        rewards, values, next_values: float arrays, shape (T,)
        terminated:  bool array, True where the episode really ended
        episode_end: bool array, True where terminated OR truncated
    Returns:
        advantages (T,), returns (T,) with returns = advantages + values
    """

    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    next_values = np.asarray(next_values, dtype=np.float64)
    terminated = np.asarray(terminated, dtype=bool)
    episode_end = np.asarray(episode_end, dtype=bool)

    T = len(rewards)

    advantages = np.zeros(T, dtype=np.float64)

    last = 0.0

    for t in reversed(range(T)):

        bootstrap = 0.0 if terminated[t] else next_values[t]

        delta = rewards[t] + gamma * bootstrap - values[t]

        carry = 0.0 if episode_end[t] else last

        last = delta + gamma * gae_lambda * carry

        advantages[t] = last

    returns = advantages + values

    return advantages.astype(np.float32), returns.astype(np.float32)


class RolloutBuffer:

    def __init__(self, state_dim, n_actions):

        self.state_dim = int(state_dim)

        self.n_actions = int(n_actions)

        self.clear()

    def clear(self):

        self.states = []
        self.masks = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.next_values = []
        self.terminated = []
        self.truncated = []

    def __len__(self):

        return len(self.actions)

    def add(self, state, mask, action, log_prob, value, reward,
            next_value, terminated, truncated):

        state = np.asarray(state, dtype=np.float32)

        mask = np.asarray(mask, dtype=bool)

        if state.shape != (self.state_dim,):
            raise ValueError(f"state shape {state.shape}, expected ({self.state_dim},)")

        if mask.shape != (self.n_actions,):
            raise ValueError(f"mask shape {mask.shape}, expected ({self.n_actions},)")

        if not mask[int(action)]:
            raise ValueError("stored action is masked (invalid)")

        for name, number in (("log_prob", log_prob), ("value", value),
                             ("reward", reward), ("next_value", next_value)):
            if not np.isfinite(number):
                raise ValueError(f"{name} must be finite")

        self.states.append(state)
        self.masks.append(mask)
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.rewards.append(float(reward))
        self.next_values.append(float(next_value))
        self.terminated.append(bool(terminated))
        self.truncated.append(bool(truncated))

    def finish(self, gamma, gae_lambda):
        """Return all data as arrays, with advantages and returns added."""

        if len(self) == 0:
            raise RuntimeError("rollout buffer is empty")

        terminated = np.array(self.terminated, dtype=bool)

        episode_end = terminated | np.array(self.truncated, dtype=bool)

        advantages, returns = compute_gae(
            self.rewards, self.values, self.next_values,
            terminated, episode_end, gamma, gae_lambda
        )

        return {
            "states": np.stack(self.states).astype(np.float32),
            "masks": np.stack(self.masks),
            "actions": np.array(self.actions, dtype=np.int64),
            "log_probs": np.array(self.log_probs, dtype=np.float32),
            "values": np.array(self.values, dtype=np.float32),
            "advantages": advantages,
            "returns": returns,
        }
