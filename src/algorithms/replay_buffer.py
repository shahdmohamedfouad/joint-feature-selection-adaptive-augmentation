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


class JointReplayBuffer:
    """Fixed-capacity replay buffer storing synchronized two-agent transitions.

    Used by QMIX so centralized mixing updates operate on aligned joint
    transitions ``(s_f, s_a, a_f, a_a, r, s'_f, s'_a, done)`` along with the
    corresponding global state vectors and per-agent action masks.
    """

    def __init__(
        self,
        feature_state_dim,
        n_feature_actions,
        aug_state_dim,
        n_aug_actions,
        global_state_dim=None,
        capacity=10000,
    ):

        if int(capacity) < 1:
            raise ValueError("capacity must be at least 1")

        self.feature_state_dim = int(feature_state_dim)
        self.n_feature_actions = int(n_feature_actions)
        self.aug_state_dim = int(aug_state_dim)
        self.n_aug_actions = int(n_aug_actions)
        self.global_state_dim = (
            self.feature_state_dim + self.aug_state_dim
            if global_state_dim is None
            else int(global_state_dim)
        )
        self.capacity = int(capacity)

        self.feature_states = np.zeros((self.capacity, self.feature_state_dim), dtype=np.float32)
        self.feature_masks = np.zeros((self.capacity, self.n_feature_actions), dtype=bool)
        self.feature_actions = np.zeros(self.capacity, dtype=np.int64)
        self.next_feature_states = np.zeros((self.capacity, self.feature_state_dim), dtype=np.float32)
        self.next_feature_masks = np.zeros((self.capacity, self.n_feature_actions), dtype=bool)

        self.aug_states = np.zeros((self.capacity, self.aug_state_dim), dtype=np.float32)
        self.aug_masks = np.zeros((self.capacity, self.n_aug_actions), dtype=bool)
        self.aug_actions = np.zeros(self.capacity, dtype=np.int64)
        self.next_aug_states = np.zeros((self.capacity, self.aug_state_dim), dtype=np.float32)
        self.next_aug_masks = np.zeros((self.capacity, self.n_aug_actions), dtype=bool)

        self.global_states = np.zeros((self.capacity, self.global_state_dim), dtype=np.float32)
        self.next_global_states = np.zeros((self.capacity, self.global_state_dim), dtype=np.float32)

        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=bool)
        self.truncated = np.zeros(self.capacity, dtype=bool)

        self._pos = 0
        self._size = 0

    def __len__(self):

        return self._size

    def clear(self):

        self._pos = 0
        self._size = 0

    @staticmethod
    def _validate_agent_transition(
        name, state, mask, action, next_state, next_mask, state_dim, n_actions
    ):

        state = np.asarray(state, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)
        mask = np.asarray(mask, dtype=bool)
        next_mask = np.asarray(next_mask, dtype=bool)

        if state.shape != (state_dim,):
            raise ValueError(
                f"{name} state shape {state.shape}, expected ({state_dim},)"
            )
        if next_state.shape != (state_dim,):
            raise ValueError(
                f"{name} next_state shape {next_state.shape}, expected ({state_dim},)"
            )
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(next_state)):
            raise ValueError(f"{name} state and next_state must be finite")

        if mask.shape != (n_actions,):
            raise ValueError(
                f"{name} mask shape {mask.shape}, expected ({n_actions},)"
            )
        if next_mask.shape != (n_actions,):
            raise ValueError(
                f"{name} next_mask shape {next_mask.shape}, expected ({n_actions},)"
            )
        if not next_mask.any():
            raise ValueError(f"{name} next_mask must have at least one valid action")

        action_int = int(action)
        if not 0 <= action_int < n_actions:
            raise ValueError(
                f"{name} action {action_int} outside [0, {n_actions - 1}]"
            )
        if not mask[action_int]:
            raise ValueError(f"{name} stored action is masked (invalid)")

        return state, mask, action_int, next_state, next_mask

    def add(
        self,
        feature_state,
        feature_mask,
        feature_action,
        aug_state,
        aug_mask,
        aug_action,
        reward,
        next_feature_state,
        next_feature_mask,
        next_aug_state,
        next_aug_mask,
        terminated,
        truncated,
        global_state=None,
        next_global_state=None,
    ):

        sf, mf, af, nsf, nmf = self._validate_agent_transition(
            "feature_agent",
            feature_state,
            feature_mask,
            feature_action,
            next_feature_state,
            next_feature_mask,
            self.feature_state_dim,
            self.n_feature_actions,
        )
        sa, ma, aa, nsa, nma = self._validate_agent_transition(
            "augmentation_agent",
            aug_state,
            aug_mask,
            aug_action,
            next_aug_state,
            next_aug_mask,
            self.aug_state_dim,
            self.n_aug_actions,
        )

        if global_state is None:
            gs = np.concatenate([sf, sa]).astype(np.float32)
        else:
            gs = np.asarray(global_state, dtype=np.float32)

        if next_global_state is None:
            ngs = np.concatenate([nsf, nsa]).astype(np.float32)
        else:
            ngs = np.asarray(next_global_state, dtype=np.float32)

        if gs.shape != (self.global_state_dim,) or ngs.shape != (self.global_state_dim,):
            raise ValueError(
                f"global_state shape {gs.shape}/{ngs.shape}, "
                f"expected ({self.global_state_dim},)"
            )
        if not np.all(np.isfinite(gs)) or not np.all(np.isfinite(ngs)):
            raise ValueError("global_state and next_global_state must be finite")

        if not np.isfinite(reward):
            raise ValueError("reward must be finite")

        idx = self._pos
        self.feature_states[idx] = sf
        self.feature_masks[idx] = mf
        self.feature_actions[idx] = af
        self.next_feature_states[idx] = nsf
        self.next_feature_masks[idx] = nmf

        self.aug_states[idx] = sa
        self.aug_masks[idx] = ma
        self.aug_actions[idx] = aa
        self.next_aug_states[idx] = nsa
        self.next_aug_masks[idx] = nma

        self.global_states[idx] = gs
        self.next_global_states[idx] = ngs

        self.rewards[idx] = float(reward)
        self.terminated[idx] = bool(terminated)
        self.truncated[idx] = bool(truncated)

        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size, rng=None):
        """Sample a minibatch of joint transitions uniformly without replacement."""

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
            "feature_states": self.feature_states[idx],
            "feature_masks": self.feature_masks[idx],
            "feature_actions": self.feature_actions[idx],
            "next_feature_states": self.next_feature_states[idx],
            "next_feature_masks": self.next_feature_masks[idx],
            "aug_states": self.aug_states[idx],
            "aug_masks": self.aug_masks[idx],
            "aug_actions": self.aug_actions[idx],
            "next_aug_states": self.next_aug_states[idx],
            "next_aug_masks": self.next_aug_masks[idx],
            "global_states": self.global_states[idx],
            "next_global_states": self.next_global_states[idx],
            "rewards": self.rewards[idx],
            "terminated": self.terminated[idx],
            "truncated": self.truncated[idx],
        }
