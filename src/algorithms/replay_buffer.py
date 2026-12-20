"""Experience replay buffer for DQN (NumPy only, no PyTorch needed).

One buffer belongs to ONE agent. It stores off-policy transitions in a fixed
capacity ring buffer, including both ``action_mask`` and ``next_action_mask``
so action masking is preserved in target Q-value calculations.

Bootstrapping rule (docs/spec.md section 8):
    * terminated      -> future return is 0
    * truncated only  -> bootstrap from masked target Q(next_state, a')
    * neither         -> bootstrap from masked target Q(next_state, a')
"""

import numpy as np


class ReplayBuffer:
    """Fixed-capacity uniform experience replay buffer."""

    def __init__(self, state_dim, n_actions, capacity=10000):

        if int(capacity) < 1:
            raise ValueError("capacity must be at least 1")

        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.capacity = int(capacity)

        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.masks = np.zeros((self.capacity, self.n_actions), dtype=bool)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.next_masks = np.zeros((self.capacity, self.n_actions), dtype=bool)
        self.terminated = np.zeros(self.capacity, dtype=bool)
        self.truncated = np.zeros(self.capacity, dtype=bool)

        self._pos = 0
        self._size = 0

    def __len__(self):

        return self._size

    def clear(self):

        self._pos = 0
        self._size = 0

    def add(self, state, mask, action, reward, next_state, next_mask,
            terminated, truncated):

        state = np.asarray(state, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)
        mask = np.asarray(mask, dtype=bool)
        next_mask = np.asarray(next_mask, dtype=bool)

        if state.shape != (self.state_dim,):
            raise ValueError(
                f"state shape {state.shape}, expected ({self.state_dim},)"
            )
        if next_state.shape != (self.state_dim,):
            raise ValueError(
                f"next_state shape {next_state.shape}, expected ({self.state_dim},)"
            )
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(next_state)):
            raise ValueError("state and next_state must be finite")

        if mask.shape != (self.n_actions,):
            raise ValueError(
                f"mask shape {mask.shape}, expected ({self.n_actions},)"
            )
        if next_mask.shape != (self.n_actions,):
            raise ValueError(
                f"next_mask shape {next_mask.shape}, expected ({self.n_actions},)"
            )
        if not next_mask.any():
            raise ValueError("next_mask must have at least one valid action")

        action_int = int(action)
        if not 0 <= action_int < self.n_actions:
            raise ValueError(f"action {action_int} outside [0, {self.n_actions - 1}]")
        if not mask[action_int]:
            raise ValueError("stored action is masked (invalid)")

        if not np.isfinite(reward):
            raise ValueError("reward must be finite")

        idx = self._pos
        self.states[idx] = state
        self.masks[idx] = mask
        self.actions[idx] = action_int
        self.rewards[idx] = float(reward)
        self.next_states[idx] = next_state
        self.next_masks[idx] = next_mask
        self.terminated[idx] = bool(terminated)
        self.truncated[idx] = bool(truncated)

        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size, rng=None):
        """Sample a minibatch of transitions uniformly without replacement."""

        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self._size < batch_size:
            raise RuntimeError(
                f"cannot sample {batch_size} transitions from buffer of size {self._size}"
            )

        if rng is None:
            rng = np.random.default_rng()

        idx = rng.choice(self._size, size=batch_size, replace=False)

        return {
            "states": self.states[idx],
            "masks": self.masks[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_states": self.next_states[idx],
            "next_masks": self.next_masks[idx],
            "terminated": self.terminated[idx],
            "truncated": self.truncated[idx],
        }
