"""DQN learner with Q-network, target network, replay buffer, epsilon-greedy
exploration and action masking (Member 2).

One ``DQNLearner`` drives ONE agent. The project uses two of them (feature
agent + augmentation agent) with separate networks, replay buffers and updates.
It follows the learner interface of docs/spec.md section 8::

    select_action(state, action_mask, *, explore=True) -> int
    observe(state, action_mask, action, reward, next_state,
            next_action_mask, terminated, truncated) -> None
    end_episode() -> None
    save(path) -> None

How it learns:
    * ``select_action`` applies ``action_mask`` in both greedy exploitation
      (setting invalid Q-values to -1e9 before argmax) and epsilon-greedy
      exploration (sampling uniformly over valid action IDs only).
    * ``observe`` stores the transition in the ``ReplayBuffer`` and performs a
      minibatch TD update once ``warmup_steps`` transitions are stored.
    * Target Q-values use the frozen target network with ``next_action_mask``
      applied, bootstrapping truncated transitions but zeroing terminal ones.
    * Target network weights are synchronized periodically from the online
      Q-network (or softly with ``tau < 1.0``).
"""

import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from src.algorithms.replay_buffer import ReplayBuffer


NEG_INF = -1e9


@dataclass
class DQNConfig:

    hidden_sizes: tuple = (64, 64)
    learning_rate: float = 5e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 10000
    warmup_steps: int = 64
    train_freq: int = 1
    target_update_freq: int = 100
    tau: float = 1.0                    # 1.0 = hard copy every target_update_freq
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 1200
    max_grad_norm: float = 10.0
    double_dqn: bool = True
    seed: int = 42


def _q_mlp(in_dim, hidden, out_dim):

    layers, last = [], in_dim

    for size in hidden:
        linear = nn.Linear(last, size)
        nn.init.orthogonal_(linear.weight, np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.ReLU()]
        last = size

    head = nn.Linear(last, out_dim)
    nn.init.orthogonal_(head.weight, 1.0)
    nn.init.zeros_(head.bias)
    layers.append(head)

    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """MLP mapping state vectors to per-action Q-values."""

    def __init__(self, state_dim, n_actions, hidden_sizes=(64, 64)):

        super().__init__()
        self.net = _q_mlp(state_dim, hidden_sizes, n_actions)

    def forward(self, states):

        return self.net(states)

    def masked_q_values(self, states, masks):

        q_values = self.forward(states)
        return q_values.masked_fill(~masks, NEG_INF)


class DQNLearner:

    def __init__(self, state_dim, n_actions, config=None, name="agent"):

        self.config = config or DQNConfig()
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.name = name

        torch.manual_seed(self.config.seed)
        self.rng = np.random.default_rng(self.config.seed)

        self.q_net = QNetwork(
            self.state_dim, self.n_actions, self.config.hidden_sizes
        )
        self.target_net = QNetwork(
            self.state_dim, self.n_actions, self.config.hidden_sizes
        )
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        for param in self.target_net.parameters():
            param.requires_grad_(False)

        self.optimizer = torch.optim.Adam(
            self.q_net.parameters(), lr=self.config.learning_rate
        )
        self.loss_fn = nn.SmoothL1Loss()

        self.buffer = ReplayBuffer(
            self.state_dim, self.n_actions, capacity=self.config.buffer_capacity
        )

        self.total_steps = 0
        self.update_count = 0
        self.episode_count = 0
        self.update_log = []        # one dict per DQN update (for reports)

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _tensor_state(state):

        return torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)

    @staticmethod
    def _tensor_mask(mask):

        return torch.as_tensor(np.asarray(mask, dtype=bool)).unsqueeze(0)

    def current_epsilon(self):
        """Linearly annealed exploration rate over ``epsilon_decay_steps``."""

        cfg = self.config
        if cfg.epsilon_decay_steps <= 0:
            return float(cfg.epsilon_end)
        frac = min(1.0, self.total_steps / float(cfg.epsilon_decay_steps))
        return float(cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start))

    def sync_target_network(self, hard=False):
        """Copy online Q-network weights to the target network."""

        if hard or self.config.tau >= 1.0:
            self.target_net.load_state_dict(self.q_net.state_dict())
            return

        tau = float(self.config.tau)
        for target_p, online_p in zip(
            self.target_net.parameters(), self.q_net.parameters()
        ):
            target_p.data.mul_(1.0 - tau).add_(online_p.data, alpha=tau)

    # -- learner interface --------------------------------------------------

    @torch.no_grad()
    def select_action(self, state, action_mask, *, explore=True):

        mask = np.asarray(action_mask, dtype=bool)
        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            raise ValueError("action_mask has no valid action")

        if explore and self.rng.random() < self.current_epsilon():
            return int(self.rng.choice(valid))

        q_values = self.q_net.masked_q_values(
            self._tensor_state(state), self._tensor_mask(mask)
        )
        return int(torch.argmax(q_values, dim=-1).item())

    def observe(self, state, action_mask, action, reward, next_state,
                next_action_mask, terminated, truncated):

        self.buffer.add(
            state, action_mask, action, reward, next_state,
            next_action_mask, terminated, truncated
        )
        self.total_steps += 1

        cfg = self.config
        min_ready = max(cfg.warmup_steps, cfg.batch_size)
        if len(self.buffer) >= min_ready and self.total_steps % cfg.train_freq == 0:
            self.update()

    def end_episode(self):

        self.episode_count += 1

    # -- the DQN update -----------------------------------------------------

    def update(self):

        cfg = self.config
        batch = self.buffer.sample(cfg.batch_size, rng=self.rng)

        states = torch.as_tensor(batch["states"])
        actions = torch.as_tensor(batch["actions"])
        rewards = torch.as_tensor(batch["rewards"])
        next_states = torch.as_tensor(batch["next_states"])
        next_masks = torch.as_tensor(batch["next_masks"])
        terminated = torch.as_tensor(batch["terminated"])

        q_all = self.q_net(states)
        q_taken = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if cfg.double_dqn:
                next_actions = self.q_net.masked_q_values(
                    next_states, next_masks
                ).argmax(dim=-1, keepdim=True)
                next_q = self.target_net.masked_q_values(
                    next_states, next_masks
                ).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_net.masked_q_values(
                    next_states, next_masks
                ).max(dim=-1).values

            bootstrap = (~terminated).float() * next_q
            targets = rewards + cfg.gamma * bootstrap

        loss = self.loss_fn(q_taken, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), cfg.max_grad_norm)
        self.optimizer.step()

        self.update_count += 1

        if cfg.tau < 1.0:
            self.sync_target_network(hard=False)
        elif self.update_count % cfg.target_update_freq == 0:
            self.sync_target_network(hard=True)

        summary = {
            "update": self.update_count,
            "step": self.total_steps,
            "loss": float(loss.item()),
            "mean_q": float(q_taken.mean().item()),
            "max_q": float(q_taken.max().item()),
            "mean_target_q": float(targets.mean().item()),
            "td_error": float((targets - q_taken).abs().mean().item()),
            "epsilon": self.current_epsilon(),
            "buffer_size": len(self.buffer),
        }
        self.update_log.append(summary)
        return summary

    # -- persistence --------------------------------------------------------

    def save(self, path):
        """Write ``<path>.pt`` (weights) and ``<path>.json`` (settings)."""

        path = os.fspath(path)
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "state_dim": self.state_dim,
            "n_actions": self.n_actions,
            "config": asdict(self.config),
            "updates": self.update_count,
            "total_steps": self.total_steps,
            "episode_count": self.episode_count,
        }, path + ".pt")

        with open(path + ".json", "w", encoding="utf-8") as handle:
            json.dump({
                "learner": "DQNLearner",
                "name": self.name,
                "state_dim": self.state_dim,
                "n_actions": self.n_actions,
                "updates": self.update_count,
                "total_steps": self.total_steps,
                "episode_count": self.episode_count,
                "config": asdict(self.config),
            }, handle, indent=2)

    @classmethod
    def load(cls, path, name="agent"):

        blob = torch.load(os.fspath(path) + ".pt", map_location="cpu")
        cfg = dict(blob["config"])
        cfg["hidden_sizes"] = tuple(cfg["hidden_sizes"])

        learner = cls(blob["state_dim"], blob["n_actions"], DQNConfig(**cfg), name)
        learner.q_net.load_state_dict(blob["q_net"])
        learner.target_net.load_state_dict(blob["target_net"])
        learner.optimizer.load_state_dict(blob["optimizer"])
        learner.update_count = int(blob["updates"])
        learner.total_steps = int(blob.get("total_steps", 0))
        learner.episode_count = int(blob.get("episode_count", 0))

        return learner
