"""MAPPO: centralized critic, decentralized actors (Phase 3, Member 3).

* Each agent has its OWN actor and sees only its OWN observation.
* ONE critic sees both observations concatenated (the global state). It is
  used only during training; acting needs the actors alone (CTDE).
* The reward is shared, so GAE is computed once from the central value and
  the same advantage updates both actors.

``MAPPOTeam`` has the same interface as ``AgentTeam`` so the existing
training and evaluation loops work with it unchanged.
"""

import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from src.agents.team import AGENT_KEYS, AgentTeam, _check_keys
from src.algorithms.ppo import NEG_INF, _mlp
from src.algorithms.rollout_buffer import compute_gae


@dataclass
class MAPPOConfig:
    hidden_sizes: tuple = (64, 64)
    critic_hidden_sizes: tuple = (128, 128)
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    rollout_steps: int = 128
    update_epochs: int = 10
    minibatch_size: int = 64
    seed: int = 42


class MAPPOLearner:

    def __init__(self, state_dims, n_actions, config=None):
        _check_keys(state_dims, "state_dims")
        _check_keys(n_actions, "n_actions")
        self.config = cfg = config or MAPPOConfig()
        self.state_dims = {k: int(state_dims[k]) for k in AGENT_KEYS}
        self.n_actions = {k: int(n_actions[k]) for k in AGENT_KEYS}

        torch.manual_seed(cfg.seed)
        self.generator = torch.Generator().manual_seed(cfg.seed)

        self.actors = nn.ModuleDict({
            k: _mlp(self.state_dims[k], cfg.hidden_sizes, self.n_actions[k], 0.01)
            for k in AGENT_KEYS
        })
        self.critic = _mlp(sum(self.state_dims.values()),
                           cfg.critic_hidden_sizes, 1, 1.0)

        self.actor_optimizer = torch.optim.Adam(
            self.actors.parameters(), lr=cfg.actor_lr, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=cfg.critic_lr, eps=1e-5)

        self.buffer = []
        self.update_log = []

    # -- helpers --------------------------------------------------------------

    def global_state(self, states):
        return np.concatenate(
            [np.asarray(states[k], dtype=np.float32) for k in AGENT_KEYS])

    def _logits(self, key, states, masks):
        return self.actors[key](states).masked_fill(~masks, NEG_INF)

    def value(self, global_states):
        return self.critic(global_states).squeeze(-1)

    # -- acting (decentralized) ----------------------------------------------

    @torch.no_grad()
    def act(self, key, state, mask, explore=True):
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            raise ValueError(f"{key}: no valid action")
        logits = self._logits(
            key,
            torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0),
            torch.as_tensor(mask).unsqueeze(0))
        if not explore:
            return int(logits.argmax(-1).item())
        probs = torch.softmax(logits, -1)
        return int(torch.multinomial(probs, 1, generator=self.generator).item())

    # -- collecting ------------------------------------------------------------

    @torch.no_grad()
    def store(self, states, masks, actions, reward, next_states,
              terminated, truncated):
        item = {
            "global": self.global_state(states),
            "reward": float(reward),
            "terminated": bool(terminated),
            "end": bool(terminated or truncated),
        }
        if not np.isfinite(item["reward"]):
            raise ValueError("reward must be finite")
        item["value"] = self.value(torch.as_tensor(item["global"])).item()
        item["next_value"] = self.value(
            torch.as_tensor(self.global_state(next_states))).item()

        for k in AGENT_KEYS:
            s = np.array(states[k], dtype=np.float32)
            m = np.array(masks[k], dtype=bool)
            a = int(actions[k])
            if not m[a]:
                raise ValueError(f"{k}: stored action is masked (invalid)")
            logits = self._logits(k, torch.as_tensor(s)[None],
                                  torch.as_tensor(m)[None])
            item[k] = (s, m, a, torch.log_softmax(logits, -1)[0, a].item())

        self.buffer.append(item)

    def end_episode(self):
        if len(self.buffer) >= self.config.rollout_steps:
            self.update()

    # -- learning (centralized) -------------------------------------------------

    def update(self):
        cfg = self.config
        if not self.buffer:
            raise RuntimeError("rollout buffer is empty")

        def column(name):
            return [t[name] for t in self.buffer]

        advantages, returns = compute_gae(
            column("reward"), column("value"), column("next_value"),
            column("terminated"), column("end"), cfg.gamma, cfg.gae_lambda)
        advantages = torch.as_tensor(advantages)
        returns = torch.as_tensor(returns)
        global_states = torch.as_tensor(np.stack(column("global")))

        data = {}
        for k in AGENT_KEYS:
            s, m, a, lp = zip(*column(k))
            data[k] = (torch.as_tensor(np.stack(s)), torch.as_tensor(np.stack(m)),
                       torch.tensor(a, dtype=torch.int64),
                       torch.tensor(lp, dtype=torch.float32))

        n = len(self.buffer)
        self.buffer = []
        stats = {}

        for _ in range(cfg.update_epochs):
            order = torch.randperm(n, generator=self.generator)
            for start in range(0, n, cfg.minibatch_size):
                idx = order[start:start + cfg.minibatch_size]
                adv = advantages[idx]
                if len(idx) > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                actor_loss = 0.0
                for k in AGENT_KEYS:
                    states, masks, actions, old = data[k]
                    log_all = torch.log_softmax(
                        self._logits(k, states[idx], masks[idx]), -1)
                    new = log_all.gather(1, actions[idx, None]).squeeze(1)
                    ratio = torch.exp(new - old[idx])
                    clipped = ratio.clamp(1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon)
                    policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
                    safe = torch.where(masks[idx], log_all, torch.zeros_like(log_all))
                    entropy = -(log_all.exp() * safe).sum(-1).mean()
                    actor_loss = actor_loss + policy_loss - cfg.entropy_coef * entropy
                    stats.setdefault(f"{k}_policy_loss", []).append(policy_loss.item())
                    stats.setdefault(f"{k}_entropy", []).append(entropy.item())

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                for k in AGENT_KEYS:
                    nn.utils.clip_grad_norm_(self.actors[k].parameters(),
                                             cfg.max_grad_norm)
                self.actor_optimizer.step()

                value_loss = 0.5 * (self.value(global_states[idx])
                                    - returns[idx]).pow(2).mean()
                self.critic_optimizer.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.critic_optimizer.step()
                stats.setdefault("value_loss", []).append(value_loss.item())

        summary = {k: float(np.mean(v)) for k, v in stats.items()}
        summary.update(update=len(self.update_log) + 1, samples=n)
        self.update_log.append(summary)
        return summary

    # -- persistence --------------------------------------------------------------

    def save(self, path):
        path = os.fspath(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        meta = {"learner": "MAPPOLearner", "state_dims": self.state_dims,
                "n_actions": self.n_actions, "config": asdict(self.config)}
        torch.save({**meta, "actors": self.actors.state_dict(),
                    "critic": self.critic.state_dict(),
                    "actor_optimizer": self.actor_optimizer.state_dict(),
                    "critic_optimizer": self.critic_optimizer.state_dict()},
                   path + ".pt")
        with open(path + ".json", "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)

    @classmethod
    def load(cls, path):
        blob = torch.load(os.fspath(path) + ".pt", map_location="cpu",
                          weights_only=True)
        cfg = dict(blob["config"])
        for key in ("hidden_sizes", "critic_hidden_sizes"):
            cfg[key] = tuple(cfg[key])
        learner = cls(blob["state_dims"], blob["n_actions"], MAPPOConfig(**cfg))
        learner.actors.load_state_dict(blob["actors"])
        learner.critic.load_state_dict(blob["critic"])
        learner.actor_optimizer.load_state_dict(blob["actor_optimizer"])
        learner.critic_optimizer.load_state_dict(blob["critic_optimizer"])
        return learner


class MAPPOTeam(AgentTeam):
    """AgentTeam whose two agents learn through one MAPPOLearner."""

    def __init__(self, feature_agent, augmentation_agent, learner=None):
        super().__init__(feature_agent, augmentation_agent)
        self.learner = learner

    @classmethod
    def create(cls, env, config=None, feature_names=None):
        team = cls.from_env(env, feature_names=feature_names)
        team.learner = MAPPOLearner(
            {"feature_agent": env.feature_state_dim,
             "augmentation_agent": env.augmentation_state_dim},
            {"feature_agent": env.n_feature_actions,
             "augmentation_agent": env.n_augmentation_actions},
            config)
        return team

    def select_actions(self, states, masks, *, explore=True):
        _check_keys(states, "states")
        _check_keys(masks, "masks")
        return {k: self.learner.act(k, states[k], masks[k], explore)
                for k in AGENT_KEYS}

    def observe(self, states, masks, actions, reward, next_states,
                next_masks, terminated, truncated):
        self.learner.store(states, masks, actions, reward, next_states,
                           terminated, truncated)

    def end_episode(self):
        self.learner.end_episode()

    def save(self, directory):
        self.learner.save(os.path.join(directory, "mappo"))
