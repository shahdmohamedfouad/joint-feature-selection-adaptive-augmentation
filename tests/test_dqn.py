"""Unit and integration tests for the DQN learner (Member 2).

Run with:
    python -m pytest tests/test_dqn.py -v

The replay-buffer tests need only NumPy. The learner tests need PyTorch and
are skipped (not failed) when it is not installed.
"""

import os
import tempfile

import numpy as np

from src.algorithms.replay_buffer import ReplayBuffer

try:
    import torch  # noqa: F401
    from src.algorithms.dqn import DQNConfig, DQNLearner
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# --------------------------------------------------------- replay buffer ---

def _fill_buffer(buf, n, terminal_at=None):

    for t in range(n):
        mask = np.ones(buf.n_actions, dtype=bool)
        state = np.full(buf.state_dim, float(t % 5) / 5.0, dtype=np.float32)
        next_state = np.full(buf.state_dim, float((t + 1) % 5) / 5.0, dtype=np.float32)
        buf.add(
            state, mask, 0, 0.1 * t, next_state, mask,
            terminated=(t == terminal_at), truncated=False,
        )


def test_replay_buffer_collects_samples_and_wraps_around():

    buf = ReplayBuffer(state_dim=4, n_actions=3, capacity=5)
    _fill_buffer(buf, 8, terminal_at=7)

    assert len(buf) == 5
    batch = buf.sample(3, rng=np.random.default_rng(0))
    assert batch["states"].shape == (3, 4)
    assert batch["masks"].shape == (3, 3)
    assert batch["next_masks"].shape == (3, 3)
    assert batch["actions"].shape == (3,)
    assert batch["rewards"].shape == (3,)
    assert batch["terminated"].shape == (3,)
    assert batch["truncated"].shape == (3,)

    buf.clear()
    assert len(buf) == 0


def test_replay_buffer_rejects_masked_action_and_bad_inputs():

    buf = ReplayBuffer(2, 3, capacity=10)
    mask = np.array([True, False, True])

    bad_cases = [
        dict(action=1),
        dict(action=5),
        dict(reward=float("nan")),
        dict(next_mask=np.zeros(3, dtype=bool)),
        dict(state=np.array([np.inf, 0.0], dtype=np.float32)),
    ]

    for bad in bad_cases:
        kwargs = dict(
            state=np.zeros(2, dtype=np.float32),
            mask=mask,
            action=0,
            reward=0.0,
            next_state=np.zeros(2, dtype=np.float32),
            next_mask=mask,
            terminated=False,
            truncated=False,
        )
        kwargs.update(bad)
        try:
            buf.add(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad}")


# --------------------------------------------------------------- learner ---

def _toy_learner(seed=0, **overrides):

    defaults = dict(
        seed=seed,
        learning_rate=5e-3,
        batch_size=16,
        buffer_capacity=500,
        warmup_steps=16,
        target_update_freq=20,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=200,
    )
    defaults.update(overrides)
    cfg = DQNConfig(**defaults)
    return DQNLearner(state_dim=6, n_actions=5, config=cfg)


def test_learner_never_picks_masked_actions():

    if not HAS_TORCH:
        return

    learner = _toy_learner()
    state = np.random.default_rng(0).random(6).astype(np.float32)
    mask = np.array([False, True, False, True, False])

    for explore in (True, False):
        for _ in range(300):
            assert learner.select_action(state, mask, explore=explore) in (1, 3)


def test_epsilon_decays_linearly_to_floor():

    if not HAS_TORCH:
        return

    learner = _toy_learner(
        epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_steps=100,
        warmup_steps=200,
    )
    assert np.isclose(learner.current_epsilon(), 1.0)

    state = np.zeros(6, dtype=np.float32)
    mask = np.ones(5, dtype=bool)
    for _ in range(50):
        learner.observe(state, mask, 0, 0.0, state, mask, False, False)
    assert np.isclose(learner.current_epsilon(), 0.55)

    for _ in range(100):
        learner.observe(state, mask, 0, 0.0, state, mask, False, False)
    assert np.isclose(learner.current_epsilon(), 0.1)


def test_target_q_masks_invalid_next_actions_and_respects_truncation():

    if not HAS_TORCH:
        return

    for use_double in (False, True):
        learner = _toy_learner(
            warmup_steps=1, batch_size=1, gamma=0.5,
            target_update_freq=1000, double_dqn=use_double,
        )

        # Force target_net (and q_net for Double DQN action selection) to prefer
        # invalid action 0 (+100) over valid action 1 (+2) over others (-5).
        with torch.no_grad():
            for net in (learner.target_net, learner.q_net):
                for p in net.parameters():
                    p.zero_()
                net.net[-1].bias.copy_(torch.tensor([100.0, 2.0, -5.0, -5.0, -5.0]))

        state = np.zeros(6, dtype=np.float32)
        mask = np.ones(5, dtype=bool)
        next_mask = np.array([False, True, True, True, True])  # action 0 invalid!

        # Truncated transition: MUST bootstrap from action 1 (Q=2.0 -> target 1 + 0.5*2 = 2.0)
        learner.observe(state, mask, 2, 1.0, state, next_mask, terminated=False, truncated=True)
        assert np.isclose(learner.update_log[-1]["mean_target_q"], 2.0, atol=1e-5)

        # Terminated transition: MUST NOT bootstrap (target = reward = 1.0)
        learner.buffer.clear()
        learner.observe(state, mask, 2, 1.0, state, next_mask, terminated=True, truncated=False)
        assert np.isclose(learner.update_log[-1]["mean_target_q"], 1.0, atol=1e-5)


def test_target_network_syncs_periodically():

    if not HAS_TORCH:
        return

    learner = _toy_learner(warmup_steps=4, batch_size=4, target_update_freq=3)
    state = np.zeros(6, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    initial_target = [p.clone() for p in learner.target_net.parameters()]

    # 3 warmup steps (no update yet), then 2 updates (< target_update_freq=3)
    for _ in range(5):
        learner.observe(state, mask, 0, 1.0, state, mask, True, False)

    assert learner.update_count == 2
    for p0, p1 in zip(initial_target, learner.target_net.parameters()):
        assert torch.equal(p0, p1)

    # 3rd update triggers hard target sync
    learner.observe(state, mask, 0, 1.0, state, mask, True, False)
    assert learner.update_count == 3
    for pt, pq in zip(learner.target_net.parameters(), learner.q_net.parameters()):
        assert torch.allclose(pt, pq)


def test_learner_is_reproducible_for_a_seed():

    if not HAS_TORCH:
        return

    state = np.full(6, 0.5, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    first = _toy_learner(seed=7)
    second = _toy_learner(seed=7)

    seq1 = [first.select_action(state, mask) for _ in range(25)]
    seq2 = [second.select_action(state, mask) for _ in range(25)]

    assert seq1 == seq2


def _bandit_episode(learner, rng):
    """Contextual toy task: action 2 always pays 1, others pay 0."""

    state = rng.random(6).astype(np.float32)
    mask = np.ones(5, dtype=bool)
    action = learner.select_action(state, mask, explore=True)
    reward = 1.0 if action == 2 else 0.0
    learner.observe(state, mask, action, reward, state, mask, True, False)
    learner.end_episode()
    return reward


def test_dqn_learns_a_simple_bandit():

    if not HAS_TORCH:
        return

    learner = _toy_learner(seed=1, epsilon_decay_steps=250)
    rng = np.random.default_rng(1)

    early = np.mean([_bandit_episode(learner, rng) for _ in range(32)])
    for _ in range(450):
        _bandit_episode(learner, rng)
    late = np.mean([
        1.0 if learner.select_action(rng.random(6).astype(np.float32), np.ones(5, dtype=bool), explore=False) == 2 else 0.0
        for _ in range(100)
    ])

    assert learner.update_count > 0
    assert late > 0.9, f"DQN did not learn the bandit (late greedy acc {late:.2f})"
    assert late > early


def test_update_is_skipped_during_warmup():

    if not HAS_TORCH:
        return

    learner = _toy_learner(warmup_steps=32, batch_size=16)
    rng = np.random.default_rng(0)

    for _ in range(10):
        _bandit_episode(learner, rng)

    assert learner.update_count == 0 and len(learner.buffer) == 10


def test_save_and_load_roundtrip():

    if not HAS_TORCH:
        return

    learner = _toy_learner(seed=3)
    rng = np.random.default_rng(3)

    for _ in range(40):
        _bandit_episode(learner, rng)

    state = rng.random(6).astype(np.float32)
    mask = np.ones(5, dtype=bool)

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "feature_agent")
        learner.save(path)
        assert os.path.exists(path + ".pt") and os.path.exists(path + ".json")
        loaded = DQNLearner.load(path)

    assert loaded.select_action(state, mask, explore=False) == \
        learner.select_action(state, mask, explore=False)
    assert loaded.update_count == learner.update_count
    assert loaded.total_steps == learner.total_steps


def test_dqn_integrates_with_env_and_agent_team():

    if not HAS_TORCH:
        return

    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from src.agents import AgentTeam
    from src.environment.joint_environment import FeatureAugmentationEnv

    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    env = FeatureAugmentationEnv(X_tr, y_tr, X_val, y_val, light_mode=True)

    fl = DQNLearner(env.feature_state_dim, env.n_feature_actions,
                    DQNConfig(seed=42, warmup_steps=4, batch_size=4), "feature_agent")
    al = DQNLearner(env.augmentation_state_dim, env.n_augmentation_actions,
                    DQNConfig(seed=1042, warmup_steps=4, batch_size=4), "augmentation_agent")
    team = AgentTeam.from_env(env, fl, al)

    for ep in range(3):
        states, info = env.reset(seed=42 if ep == 0 else None)
        done = False
        while not done:
            masks = info["action_masks"]
            actions = team.select_actions(states, masks, explore=True)
            next_states, reward, terminated, truncated, next_info = env.step(actions)
            team.observe(states, masks, actions, reward, next_states,
                         next_info["action_masks"], terminated, truncated)
            states, info = next_states, next_info
            done = terminated or truncated
        team.end_episode()

    assert fl.episode_count == 3 and al.episode_count == 3
    assert fl.update_count > 0 and al.update_count > 0


# ---------------------------------------------------------------- runner ---

def run_all():

    tests = [(n, f) for n, f in globals().items()
             if n.startswith("test_") and callable(f)]

    for name, function in tests:
        function()
        print(f"PASS {name}")

    if not HAS_TORCH:
        print("NOTE: PyTorch not installed - learner tests were skipped.")

    print(f"\n{len(tests)} tests ran.")


if __name__ == "__main__":
    run_all()
