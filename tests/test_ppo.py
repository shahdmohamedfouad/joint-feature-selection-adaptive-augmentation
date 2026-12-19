"""Unit tests for the PPO learner (Member 3).

Run with either:
    python -m tests.test_ppo
    python -m pytest tests/test_ppo.py

The GAE / buffer tests need only NumPy. The learner tests need PyTorch and
are skipped (not failed) when it is not installed.
"""

import os
import tempfile

import numpy as np

from src.algorithms.rollout_buffer import RolloutBuffer, compute_gae

try:
    import torch  # noqa: F401
    from src.algorithms.ppo import PPOConfig, PPOLearner
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ---------------------------------------------------------------- GAE ------

def test_gae_matches_hand_calculation():

    # one episode of 3 steps, terminates at the end
    r = [1.0, 0.0, 2.0]
    v = [0.5, 0.4, 0.3]
    nv = [0.4, 0.3, 0.9]            # last one must be ignored (terminated)
    term = [False, False, True]
    end = [False, False, True]
    g, lam = 0.9, 0.8

    d2 = 2.0 + 0 - 0.3
    d1 = 0.0 + g * 0.3 - 0.4
    d0 = 1.0 + g * 0.4 - 0.5
    a2 = d2
    a1 = d1 + g * lam * a2
    a0 = d0 + g * lam * a1

    adv, ret = compute_gae(r, v, nv, term, end, g, lam)

    assert np.allclose(adv, [a0, a1, a2], atol=1e-5)
    assert np.allclose(ret, np.array([a0, a1, a2]) + v, atol=1e-5)


def test_gae_truncation_bootstraps_but_terminal_does_not():

    args = dict(rewards=[1.0], values=[0.0], next_values=[10.0])

    adv_trunc, _ = compute_gae(terminated=[False], episode_end=[True],
                               gamma=0.5, gae_lambda=0.9, **args)
    adv_term, _ = compute_gae(terminated=[True], episode_end=[True],
                              gamma=0.5, gae_lambda=0.9, **args)

    assert np.isclose(adv_trunc[0], 1.0 + 0.5 * 10.0)   # bootstrapped
    assert np.isclose(adv_term[0], 1.0)                 # not bootstrapped


def test_gae_does_not_leak_across_episodes():

    # two 1-step episodes back to back; a huge reward in the 2nd episode
    # must not change the advantage of the 1st one
    base = compute_gae([1, 0], [0, 0], [0, 0], [True, True], [True, True])[0]
    big = compute_gae([1, 99], [0, 0], [0, 0], [True, True], [True, True])[0]

    assert base[0] == big[0]


# ------------------------------------------------------------- buffer ------

def _fill(buf, n, terminal_at=None):

    for t in range(n):
        mask = np.ones(buf.n_actions, dtype=bool)
        buf.add(np.zeros(buf.state_dim), mask, 0, -1.0, 0.0, 0.1, 0.0,
                terminated=(t == terminal_at), truncated=False)


def test_buffer_collects_and_clears():

    buf = RolloutBuffer(4, 3)
    _fill(buf, 5, terminal_at=4)

    data = buf.finish(0.99, 0.95)

    assert len(buf) == 5
    assert data["states"].shape == (5, 4)
    assert data["masks"].shape == (5, 3)
    assert data["advantages"].shape == (5,)

    buf.clear()
    assert len(buf) == 0


def test_buffer_rejects_masked_action_and_bad_numbers():

    buf = RolloutBuffer(2, 3)
    mask = np.array([True, False, True])

    for bad in (dict(action=1), dict(reward=float("nan"))):
        kwargs = dict(state=np.zeros(2), mask=mask, action=0, log_prob=-1.0,
                      value=0.0, reward=0.0, next_value=0.0,
                      terminated=False, truncated=False)
        kwargs.update(bad)
        try:
            buf.add(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad}")


# ------------------------------------------------------------ learner ------

def _toy_learner(seed=0, **overrides):

    cfg = PPOConfig(seed=seed, rollout_steps=32, minibatch_size=16,
                    update_epochs=4, **overrides)

    return PPOLearner(state_dim=6, n_actions=5, config=cfg)


def test_learner_never_picks_masked_actions():

    if not HAS_TORCH:
        return

    learner = _toy_learner()
    state = np.random.default_rng(0).random(6).astype(np.float32)
    mask = np.array([False, True, False, True, False])

    for explore in (True, False):
        for _ in range(300):
            assert learner.select_action(state, mask, explore=explore) in (1, 3)


def test_learner_is_reproducible_for_a_seed():

    if not HAS_TORCH:
        return

    state = np.full(6, 0.5, dtype=np.float32)
    mask = np.ones(5, dtype=bool)

    a = [_toy_learner(seed=7).select_action(state, mask) for _ in range(1)]
    first = _toy_learner(seed=7)
    second = _toy_learner(seed=7)

    seq1 = [first.select_action(state, mask) for _ in range(20)]
    seq2 = [second.select_action(state, mask) for _ in range(20)]

    assert seq1 == seq2 and a is not None


def _bandit_episode(learner, rng):
    """Contextual toy task: action 2 always pays 1, others pay 0."""

    state = rng.random(6).astype(np.float32)
    mask = np.ones(5, dtype=bool)
    action = learner.select_action(state, mask)
    reward = 1.0 if action == 2 else 0.0
    learner.observe(state, mask, action, reward, state, mask, True, False)
    learner.end_episode()
    return reward


def test_ppo_learns_a_simple_bandit():

    if not HAS_TORCH:
        return

    learner = _toy_learner(seed=1)
    rng = np.random.default_rng(1)

    early = np.mean([_bandit_episode(learner, rng) for _ in range(64)])
    for _ in range(1500):
        _bandit_episode(learner, rng)
    late = np.mean([_bandit_episode(learner, rng) for _ in range(200)])

    assert learner.update_count > 0
    assert late > 0.9, f"PPO did not learn the bandit (late reward {late:.2f})"
    assert late > early


def test_update_is_skipped_until_enough_data():

    if not HAS_TORCH:
        return

    learner = _toy_learner()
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
        loaded = PPOLearner.load(path)

    assert loaded.select_action(state, mask, explore=False) == \
        learner.select_action(state, mask, explore=False)


# ------------------------------------------------------------- runner ------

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
