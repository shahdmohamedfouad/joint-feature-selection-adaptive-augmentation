"""Unit and integration tests for QMIX, QMIXMixingNetwork, JointReplayBuffer,
and the No-XAI-State ablation wrapper (Phase 3).

Run with:
    python -m pytest tests/test_qmix.py -v
"""

import os
import tempfile

import numpy as np

from src.agents import AgentTeam
from src.algorithms.no_xai import (
    NoXAILearnerAdapter,
    no_xai_state_dims,
    strip_xai_from_state,
)
from src.algorithms.replay_buffer import JointReplayBuffer
from src.environment.state import (
    augmentation_state_dim,
    feature_state_dim,
)

try:
    import torch
    from src.algorithms.dqn import DQNConfig, DQNLearner
    from src.algorithms.qmix import (
        QMIXConfig,
        QMIXLearner,
        QMIXMixingNetwork,
    )
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ------------------------------------------------------ JointReplayBuffer ---

def test_joint_replay_buffer_collects_samples_and_wraps_around():

    buf = JointReplayBuffer(
        feature_state_dim=6,
        n_feature_actions=4,
        aug_state_dim=3,
        n_aug_actions=5,
        capacity=5,
    )
    assert buf.global_state_dim == 9

    for t in range(8):
        sf = np.full(6, float(t) / 10.0, dtype=np.float32)
        sa = np.full(3, float(t) / 10.0, dtype=np.float32)
        mf = np.ones(4, dtype=bool)
        ma = np.ones(5, dtype=bool)
        buf.add(
            sf, mf, t % 4,
            sa, ma, t % 5,
            0.1 * t,
            sf + 0.05, mf,
            sa + 0.05, ma,
            terminated=(t == 7),
            truncated=False,
        )

    assert len(buf) == 5
    batch = buf.sample(3, rng=np.random.default_rng(0))
    assert batch["feature_states"].shape == (3, 6)
    assert batch["aug_states"].shape == (3, 3)
    assert batch["global_states"].shape == (3, 9)
    assert batch["next_global_states"].shape == (3, 9)
    assert batch["feature_actions"].shape == (3,)
    assert batch["aug_actions"].shape == (3,)
    assert batch["rewards"].shape == (3,)
    assert batch["terminated"].shape == (3,)

    buf.clear()
    assert len(buf) == 0


def test_joint_replay_buffer_rejects_masked_and_invalid_inputs():

    buf = JointReplayBuffer(4, 3, 2, 3, capacity=10)
    mf = np.array([True, False, True])
    ma = np.array([False, True, True])
    sf = np.zeros(4, dtype=np.float32)
    sa = np.zeros(2, dtype=np.float32)

    bad_cases = [
        dict(feature_action=1),
        dict(aug_action=0),
        dict(reward=float("nan")),
        dict(next_feature_mask=np.zeros(3, dtype=bool)),
        dict(aug_state=np.array([np.inf, 0.0], dtype=np.float32)),
    ]

    for bad in bad_cases:
        kwargs = dict(
            feature_state=sf,
            feature_mask=mf,
            feature_action=0,
            aug_state=sa,
            aug_mask=ma,
            aug_action=1,
            reward=0.0,
            next_feature_state=sf,
            next_feature_mask=mf,
            next_aug_state=sa,
            next_aug_mask=ma,
            terminated=False,
            truncated=False,
        )
        kwargs.update(bad)
        try:
            buf.add(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad}")


# ------------------------------------------------------- QMIXMixingNetwork --

def test_mixing_network_monotonicity_and_nonnegative_weights():

    if not HAS_TORCH:
        return

    torch.manual_seed(0)
    mixer = QMIXMixingNetwork(n_agents=2, state_dim=10, mixing_embed_dim=16)

    states = torch.randn(12, 10)
    w1, b1, w2, b2 = mixer.mixing_weights(states)
    assert w1.shape == (12, 2, 16)
    assert b1.shape == (12, 1, 16)
    assert w2.shape == (12, 16, 1)
    assert b2.shape == (12, 1, 1)
    assert torch.all(w1 >= 0)
    assert torch.all(w2 >= 0)

    q_base = torch.randn(12, 2, requires_grad=True)
    q_tot = mixer(q_base, states)
    assert q_tot.shape == (12,)

    # Gradient dQ_tot / dQ_i must be >= 0 everywhere (IGM monotonicity).
    grads = torch.autograd.grad(q_tot.sum(), q_base)[0]
    assert torch.all(grads >= -1e-7)

    # Finite-difference monotonicity check for each agent.
    with torch.no_grad():
        for agent_idx in range(2):
            q_higher = q_base.clone()
            q_higher[:, agent_idx] += 0.5
            q_tot_higher = mixer(q_higher, states)
            assert torch.all(q_tot_higher >= q_tot - 1e-6)


# ------------------------------------------------------------ QMIXLearner ---

def _toy_qmix(seed=0, **overrides):

    defaults = dict(
        seed=seed,
        learning_rate=5e-3,
        mixing_embed_dim=16,
        hypernet_embed=32,
        batch_size=16,
        buffer_capacity=500,
        warmup_steps=16,
        target_update_freq=20,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=200,
    )
    defaults.update(overrides)
    cfg = QMIXConfig(**defaults)
    return QMIXLearner(
        feature_state_dim=6,
        n_feature_actions=4,
        aug_state_dim=4,
        n_aug_actions=3,
        config=cfg,
    )


def test_qmix_never_picks_masked_actions():

    if not HAS_TORCH:
        return

    qmix = _toy_qmix()
    rng = np.random.default_rng(0)
    states = {
        "feature_agent": rng.random(6).astype(np.float32),
        "augmentation_agent": rng.random(4).astype(np.float32),
    }
    masks = {
        "feature_agent": np.array([False, True, False, True]),
        "augmentation_agent": np.array([True, False, False]),
    }

    for explore in (True, False):
        for _ in range(200):
            actions = qmix.select_actions(states, masks, explore=explore)
            assert actions["feature_agent"] in (1, 3)
            assert actions["augmentation_agent"] == 0


def test_qmix_target_q_respects_masks_and_truncation():

    if not HAS_TORCH:
        return

    for use_double in (False, True):
        qmix = _toy_qmix(
            warmup_steps=1,
            batch_size=1,
            gamma=0.5,
            target_update_freq=1000,
            double_q=use_double,
        )

        # Force target_feature_q_net / feature_q_net to strongly prefer masked action 0 (+50)
        # over valid action 1 (+1), and zero out mixer biases/weights except linear sum = Q_f + Q_a.
        with torch.no_grad():
            for net in (qmix.target_feature_q_net, qmix.feature_q_net):
                for p in net.parameters():
                    p.zero_()
                net.net[-1].bias.copy_(torch.tensor([50.0, 1.0, -5.0, -5.0]))
            for net in (qmix.target_aug_q_net, qmix.aug_q_net):
                for p in net.parameters():
                    p.zero_()
                net.net[-1].bias.copy_(torch.tensor([20.0, 2.0, -5.0]))

            # Set target_mixer to compute a deterministic positive constant function of valid Qs:
            # Make hyper_w1/hyper_w2 weights zero and biases yield constant 1.0, hyper_b1=0, hyper_b2=0
            # Wait: ELU(q * 1 + 0) * 1 + 0 = q for q >= 0!
            for p in qmix.target_mixer.parameters():
                p.zero_()
            qmix.target_mixer.hyper_w1[-1].bias.fill_(1.0)  # all 1s -> shape (2 * embed,)
            qmix.target_mixer.hyper_w2[-1].bias.fill_(1.0 / qmix.config.mixing_embed_dim)

        states = {
            "feature_agent": np.zeros(6, dtype=np.float32),
            "augmentation_agent": np.zeros(4, dtype=np.float32),
        }
        masks = {
            "feature_agent": np.ones(4, dtype=bool),
            "augmentation_agent": np.ones(3, dtype=bool),
        }
        next_masks = {
            "feature_agent": np.array([False, True, True, True]),
            "augmentation_agent": np.array([False, True, True]),
        }

        # Valid max Q_f = 1.0, Q_a = 2.0 -> sum = 3.0 -> ELU(3.0) = 3.0 -> Q_tot = 3.0.
        # Truncated: target = reward (1.0) + 0.5 * 3.0 = 2.5
        qmix.observe_joint(
            states, masks, {"feature_agent": 2, "augmentation_agent": 2},
            1.0, states, next_masks, terminated=False, truncated=True,
        )
        assert np.isclose(qmix.update_log[-1]["mean_target_q_tot"], 2.5, atol=1e-5)

        # Terminated: target = reward = 1.0
        qmix.buffer.clear()
        qmix.observe_joint(
            states, masks, {"feature_agent": 2, "augmentation_agent": 2},
            1.0, states, next_masks, terminated=True, truncated=False,
        )
        assert np.isclose(qmix.update_log[-1]["mean_target_q_tot"], 1.0, atol=1e-5)


def test_qmix_target_sync_and_seed_reproducibility():

    if not HAS_TORCH:
        return

    q1 = _toy_qmix(seed=11)
    q2 = _toy_qmix(seed=11)
    states = {
        "feature_agent": np.full(6, 0.4, dtype=np.float32),
        "augmentation_agent": np.full(4, 0.2, dtype=np.float32),
    }
    masks = {
        "feature_agent": np.ones(4, dtype=bool),
        "augmentation_agent": np.ones(3, dtype=bool),
    }
    assert [q1.select_actions(states, masks) for _ in range(20)] == [
        q2.select_actions(states, masks) for _ in range(20)
    ]

    qmix = _toy_qmix(warmup_steps=4, batch_size=4, target_update_freq=3)
    init_mixer = [p.clone() for p in qmix.target_mixer.parameters()]
    for _ in range(5):
        qmix.observe_joint(
            states, masks, {"feature_agent": 0, "augmentation_agent": 0},
            0.5, states, masks, True, False,
        )
    assert qmix.update_count == 2
    for p0, p1 in zip(init_mixer, qmix.target_mixer.parameters()):
        assert torch.equal(p0, p1)

    qmix.observe_joint(
        states, masks, {"feature_agent": 0, "augmentation_agent": 0},
        0.5, states, masks, True, False,
    )
    assert qmix.update_count == 3
    for pt, po in zip(qmix.target_mixer.parameters(), qmix.mixer.parameters()):
        assert torch.allclose(pt, po)


def test_qmix_learns_coordinated_two_agent_game():
    """Two-agent cooperative coordination game: reward = 1.0 iff a_f == a_a == 1."""

    if not HAS_TORCH:
        return

    qmix = _toy_qmix(
        seed=5,
        learning_rate=3e-3,
        epsilon_decay_steps=250,
        batch_size=32,
        warmup_steps=32,
    )
    rng = np.random.default_rng(5)
    masks = {
        "feature_agent": np.ones(4, dtype=bool),
        "augmentation_agent": np.ones(3, dtype=bool),
    }

    def play_step(explore=True):
        states = {
            "feature_agent": rng.random(6).astype(np.float32),
            "augmentation_agent": rng.random(4).astype(np.float32),
        }
        actions = qmix.select_actions(states, masks, explore=explore)
        reward = 1.0 if (actions["feature_agent"] == 1 and actions["augmentation_agent"] == 1) else 0.0
        if explore:
            qmix.observe_joint(states, masks, actions, reward, states, masks, True, False)
            qmix.end_episode()
        return reward

    early = np.mean([play_step(True) for _ in range(40)])
    for _ in range(500):
        play_step(True)
    late = np.mean([play_step(False) for _ in range(60)])

    assert qmix.update_count > 0
    assert late > 0.9, f"QMIX did not solve cooperative game (late={late:.2f})"
    assert late > early


def test_qmix_save_and_load_roundtrip():

    if not HAS_TORCH:
        return

    qmix = _toy_qmix(seed=9)
    rng = np.random.default_rng(9)
    masks = {
        "feature_agent": np.ones(4, dtype=bool),
        "augmentation_agent": np.ones(3, dtype=bool),
    }
    for _ in range(30):
        s = {
            "feature_agent": rng.random(6).astype(np.float32),
            "augmentation_agent": rng.random(4).astype(np.float32),
        }
        a = qmix.select_actions(s, masks, explore=True)
        qmix.observe_joint(s, masks, a, 1.0, s, masks, True, False)
        qmix.end_episode()

    probe = {
        "feature_agent": rng.random(6).astype(np.float32),
        "augmentation_agent": rng.random(4).astype(np.float32),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "qmix")
        qmix.save(path)
        assert os.path.exists(path + ".pt") and os.path.exists(path + ".json")
        loaded = QMIXLearner.load(path)

    assert loaded.select_actions(probe, masks, explore=False) == \
        qmix.select_actions(probe, masks, explore=False)
    assert loaded.update_count == qmix.update_count
    assert loaded.total_steps == qmix.total_steps
    assert loaded.episode_count == qmix.episode_count


# ------------------------------------------- No-XAI Ablation & Env Integr. --

def test_no_xai_state_dims_and_stripping():

    f_dim, a_dim = no_xai_state_dims(30, 2)
    assert f_dim == 2 * 30 + 2
    assert a_dim == 3 * 2 + 1

    f_full = np.arange(feature_state_dim(30, 2), dtype=np.float32) / 200.0
    a_full = np.arange(augmentation_state_dim(2), dtype=np.float32) / 20.0

    f_stripped = strip_xai_from_state(f_full, "feature_agent", 30, 2)
    a_stripped = strip_xai_from_state(a_full, "augmentation_agent", 30, 2)
    assert f_stripped.shape == (f_dim,)
    assert a_stripped.shape == (a_dim,)

    # Verify SHAP slice [30:90] and weak_region slice [6:8] were removed
    assert np.allclose(f_stripped[:30], f_full[:30])
    assert np.allclose(f_stripped[30:], f_full[90:])
    assert np.allclose(a_stripped[:6], a_full[:6])
    assert np.allclose(a_stripped[6:], a_full[8:])


def test_qmix_and_no_xai_integrate_with_env_and_agent_team():

    if not HAS_TORCH:
        return

    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from src.environment.joint_environment import FeatureAugmentationEnv

    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Full QMIX with AgentTeam
    env = FeatureAugmentationEnv(X_tr, y_tr, X_val, y_val, light_mode=True)
    qmix = QMIXLearner.from_env(
        env, QMIXConfig(seed=42, warmup_steps=4, batch_size=4)
    )
    fl, al = qmix.as_agent_learners()
    team = AgentTeam.from_env(env, fl, al)

    for ep in range(3):
        states, info = env.reset(seed=42 if ep == 0 else None)
        done = False
        while not done:
            masks = info["action_masks"]
            actions = team.select_actions(states, masks, explore=True)
            next_states, reward, terminated, truncated, next_info = env.step(actions)
            team.observe(
                states, masks, actions, reward,
                next_states, next_info["action_masks"],
                terminated, truncated,
            )
            states, info = next_states, next_info
            done = terminated or truncated
        team.end_episode()

    assert qmix.episode_count == 3
    assert qmix.update_count > 0

    # 2. No-XAI ablation with AgentTeam (both DQN and QMIX)
    env_noxai = FeatureAugmentationEnv(
        X_tr, y_tr, X_val, y_val, light_mode=True, use_xai=False
    )
    f_dim, a_dim = no_xai_state_dims(env_noxai.n_features, env_noxai.n_classes)

    dqn_f = NoXAILearnerAdapter(
        DQNLearner(f_dim, env_noxai.n_feature_actions, DQNConfig(seed=42, warmup_steps=4, batch_size=4)),
        "feature_agent", env_noxai.n_features, env_noxai.n_classes,
    )
    dqn_a = NoXAILearnerAdapter(
        DQNLearner(a_dim, env_noxai.n_augmentation_actions, DQNConfig(seed=1042, warmup_steps=4, batch_size=4)),
        "augmentation_agent", env_noxai.n_features, env_noxai.n_classes,
    )
    team_dqn_nx = AgentTeam.from_env(env_noxai, dqn_f, dqn_a)

    qmix_nx = QMIXLearner(
        f_dim, env_noxai.n_feature_actions,
        a_dim, env_noxai.n_augmentation_actions,
        QMIXConfig(seed=42, warmup_steps=4, batch_size=4),
    )
    qf_raw, qa_raw = qmix_nx.as_agent_learners()
    team_qmix_nx = AgentTeam.from_env(
        env_noxai,
        NoXAILearnerAdapter(qf_raw, "feature_agent", env_noxai.n_features, env_noxai.n_classes),
        NoXAILearnerAdapter(qa_raw, "augmentation_agent", env_noxai.n_features, env_noxai.n_classes),
    )

    for team_nx in (team_dqn_nx, team_qmix_nx):
        states, info = env_noxai.reset(seed=42)
        done = False
        while not done:
            masks = info["action_masks"]
            actions = team_nx.select_actions(states, masks, explore=True)
            next_states, reward, terminated, truncated, next_info = env_noxai.step(actions)
            team_nx.observe(
                states, masks, actions, reward,
                next_states, next_info["action_masks"],
                terminated, truncated,
            )
            states, info = next_states, next_info
            done = terminated or truncated
        team_nx.end_episode()

    assert dqn_f.episode_count == 1
    assert qmix_nx.episode_count == 1
