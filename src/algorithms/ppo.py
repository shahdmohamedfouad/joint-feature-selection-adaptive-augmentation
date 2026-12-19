"""PPO learner with an actor-critic network, GAE, clipped objective and
action masking (Phase 2, Member 3).

One ``PPOLearner`` drives ONE agent. The project uses two of them (feature
agent + augmentation agent) with separate networks and separate updates.
It follows the learner interface of docs/spec.md section 8::

    select_action(state, action_mask, *, explore=True) -> int
    observe(state, action_mask, action, reward, next_state,
            next_action_mask, terminated, truncated) -> None
    end_episode() -> None
    save(path) -> None

How it learns:
    * ``observe`` stores the transition (with log-prob and value recomputed
      from the current policy, so it does not depend on ``select_action``).
    * ``end_episode`` runs a PPO update when the buffer holds at least
      ``rollout_steps`` transitions. Updating only at episode ends keeps every
      rollout on-policy.
    * Invalid actions get a logit of -1e9 before the softmax, in action
      selection AND in the update, so they have probability 0 and never
      receive gradient.
"""

import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from src.algorithms.rollout_buffer import RolloutBuffer


NEG_INF = -1e9


@dataclass
class PPOConfig:

    hidden_sizes: tuple = (64, 64)
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    rollout_steps: int = 128        # transitions collected before an update
    update_epochs: int = 10
    minibatch_size: int = 64
    target_kl: float = None         # e.g. 0.03 stops an update early
    seed: int = 42


def _mlp(in_dim, hidden, out_dim, out_gain):

    layers, last = [], in_dim

    for size in hidden:

        linear = nn.Linear(last, size)
        nn.init.orthogonal_(linear.weight, np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        last = size

    head = nn.Linear(last, out_dim)
    nn.init.orthogonal_(head.weight, out_gain)
    nn.init.zeros_(head.bias)
    layers.append(head)

    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Separate actor (logits) and critic (state value) networks."""

    def __init__(self, state_dim, n_actions, hidden_sizes=(64, 64)):

        super().__init__()

        self.actor = _mlp(state_dim, hidden_sizes, n_actions, 0.01)

        self.critic = _mlp(state_dim, hidden_sizes, 1, 1.0)

    def masked_logits(self, states, masks):

        logits = self.actor(states)

        return logits.masked_fill(~masks, NEG_INF)

    def value(self, states):

        return self.critic(states).squeeze(-1)


class PPOLearner:

    def __init__(self, state_dim, n_actions, config=None, name="agent"):

        self.config = config or PPOConfig()

        self.state_dim = int(state_dim)

        self.n_actions = int(n_actions)

        self.name = name

        torch.manual_seed(self.config.seed)

        self.generator = torch.Generator().manual_seed(self.config.seed)

        self.net = ActorCritic(
            self.state_dim, self.n_actions, self.config.hidden_sizes
        )

        self.optimizer = torch.optim.Adam(
            self.net.parameters(), lr=self.config.learning_rate, eps=1e-5
        )

        self.buffer = RolloutBuffer(self.state_dim, self.n_actions)

        self.update_count = 0

        self.update_log = []        # one dict per PPO update (for reports)

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _tensor_state(state):

        return torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)

    @staticmethod
    def _tensor_mask(mask):

        return torch.as_tensor(np.asarray(mask, dtype=bool)).unsqueeze(0)

    # -- learner interface ----------------------------------------------------

    @torch.no_grad()
    def select_action(self, state, action_mask, *, explore=True):

        logits = self.net.masked_logits(
            self._tensor_state(state), self._tensor_mask(action_mask)
        )

        if not explore:

            return int(torch.argmax(logits, dim=-1).item())

        probs = torch.softmax(logits, dim=-1)

        return int(torch.multinomial(probs, 1, generator=self.generator).item())

    @torch.no_grad()
    def observe(self, state, action_mask, action, reward, next_state,
                next_action_mask, terminated, truncated):

        s = self._tensor_state(state)

        m = self._tensor_mask(action_mask)

        logits = self.net.masked_logits(s, m)

        log_prob = torch.log_softmax(logits, dim=-1)[0, int(action)].item()

        value = self.net.value(s).item()

        next_value = self.net.value(self._tensor_state(next_state)).item()

        self.buffer.add(
            state, action_mask, action, log_prob, value, reward,
            next_value, terminated, truncated
        )

    def end_episode(self):

        if len(self.buffer) >= self.config.rollout_steps:

            self.update()

    # -- the PPO update ---------------------------------------------------------

    def update(self):

        cfg = self.config

        data = self.buffer.finish(cfg.gamma, cfg.gae_lambda)

        self.buffer.clear()

        states = torch.as_tensor(data["states"])
        masks = torch.as_tensor(data["masks"])
        actions = torch.as_tensor(data["actions"])
        old_log_probs = torch.as_tensor(data["log_probs"])
        advantages = torch.as_tensor(data["advantages"])
        returns = torch.as_tensor(data["returns"])

        n = len(actions)

        stats = {"policy_loss": [], "value_loss": [], "entropy": [],
                 "approx_kl": [], "clip_fraction": []}

        stop = False

        for _ in range(cfg.update_epochs):

            order = torch.randperm(n, generator=self.generator)

            for start in range(0, n, cfg.minibatch_size):

                idx = order[start:start + cfg.minibatch_size]

                adv = advantages[idx]

                if len(idx) > 1:

                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                logits = self.net.masked_logits(states[idx], masks[idx])

                log_all = torch.log_softmax(logits, dim=-1)

                new_log_probs = log_all.gather(1, actions[idx].unsqueeze(1)).squeeze(1)

                ratio = torch.exp(new_log_probs - old_log_probs[idx])

                unclipped = ratio * adv

                clipped = torch.clamp(
                    ratio, 1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon
                ) * adv

                policy_loss = -torch.min(unclipped, clipped).mean()

                value_loss = 0.5 * (self.net.value(states[idx]) - returns[idx]).pow(2).mean()

                # entropy over valid actions only (masked ones have p = 0)
                probs = log_all.exp()

                entropy = -(probs * torch.where(
                    masks[idx], log_all, torch.zeros_like(log_all)
                )).sum(-1).mean()

                loss = (policy_loss + cfg.value_coef * value_loss
                        - cfg.entropy_coef * entropy)

                self.optimizer.zero_grad()

                loss.backward()

                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)

                self.optimizer.step()

                with torch.no_grad():

                    log_ratio = new_log_probs - old_log_probs[idx]

                    approx_kl = ((ratio - 1) - log_ratio).mean().item()

                    clip_fraction = ((ratio - 1).abs() > cfg.clip_epsilon).float().mean().item()

                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(approx_kl)
                stats["clip_fraction"].append(clip_fraction)

                if cfg.target_kl is not None and approx_kl > 1.5 * cfg.target_kl:

                    stop = True

                    break

            if stop:

                break

        self.update_count += 1

        summary = {k: float(np.mean(v)) for k, v in stats.items()}

        summary["update"] = self.update_count

        summary["samples"] = n

        self.update_log.append(summary)

        return summary

    # -- persistence ------------------------------------------------------------

    def save(self, path):
        """Write ``<path>.pt`` (weights) and ``<path>.json`` (settings)."""

        path = os.fspath(path)

        folder = os.path.dirname(path)

        if folder:

            os.makedirs(folder, exist_ok=True)

        torch.save({
            "net": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "state_dim": self.state_dim,
            "n_actions": self.n_actions,
            "config": asdict(self.config),
            "updates": self.update_count,
        }, path + ".pt")

        with open(path + ".json", "w", encoding="utf-8") as handle:

            json.dump({
                "learner": "PPOLearner", "name": self.name,
                "state_dim": self.state_dim, "n_actions": self.n_actions,
                "updates": self.update_count, "config": asdict(self.config),
            }, handle, indent=2)

    @classmethod
    def load(cls, path, name="agent"):

        blob = torch.load(os.fspath(path) + ".pt", map_location="cpu")

        cfg = dict(blob["config"])

        cfg["hidden_sizes"] = tuple(cfg["hidden_sizes"])

        learner = cls(blob["state_dim"], blob["n_actions"], PPOConfig(**cfg), name)

        learner.net.load_state_dict(blob["net"])

        learner.optimizer.load_state_dict(blob["optimizer"])

        learner.update_count = blob["updates"]

        return learner
