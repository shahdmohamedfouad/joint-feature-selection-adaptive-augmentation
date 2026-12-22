"""Unit tests: MAPPO, ablation teams, data cap and the augmentation table."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.analyze_phase3_m3 import paired
from scripts.train_phase3 import cap_training_rows, make_team, train
from scripts.tune_phase3 import SPACE, sample_trials
from src.algorithms.mappo import MAPPOConfig, MAPPOLearner
from src.environment.joint_environment import FeatureAugmentationEnv
from src.gui.augmentation_table import read_rows

FS, AUG = "feature_agent", "augmentation_agent"


def small_env():
    rng = np.random.default_rng(0)
    y = np.array([0] * 40 + [1] * 15)
    X = rng.normal(size=(55, 4)) + y[:, None]
    return FeatureAugmentationEnv(X, y, X[::2], y[::2], light_mode=True, use_xai=False)


def learner(**kw):
    return MAPPOLearner({FS: 3, AUG: 2}, {FS: 4, AUG: 5},
                        MAPPOConfig(rollout_steps=4, **kw))


def fill(agent, n=8):
    rng = np.random.default_rng(1)
    for i in range(n):
        states = {FS: rng.random(3), AUG: rng.random(2)}
        masks = {FS: np.array([1, 1, 0, 1], bool), AUG: np.array([0, 1, 1, 1, 1], bool)}
        actions = {k: agent.act(k, states[k], masks[k]) for k in (FS, AUG)}
        agent.store(states, masks, actions, rng.random(), states, i % 4 == 3, False)


def test_masked_actions_are_never_chosen():
    agent = learner()
    mask = np.array([False, False, True, False])
    for explore in (True, False):
        assert agent.act(FS, np.ones(3), mask, explore) == 2
    with pytest.raises(ValueError):
        agent.act(FS, np.ones(3), np.zeros(4, bool))


def test_centralized_critic_and_decentralized_actors():
    agent = learner()
    assert agent.critic[0].in_features == 5
    assert agent.actors[FS][0].in_features == 3
    assert agent.actors[AUG][0].in_features == 2


def test_update_changes_all_networks_and_clears_buffer():
    agent = learner()
    before = {n: p.clone() for n, p in
              list(agent.actors.named_parameters()) + list(agent.critic.named_parameters(prefix="critic"))}
    fill(agent)
    agent.end_episode()
    after = dict(list(agent.actors.named_parameters()) + list(agent.critic.named_parameters(prefix="critic")))
    for prefix in (FS, AUG, "critic"):
        assert any(not torch.equal(before[n], after[n]) for n in before if n.startswith(prefix))
    assert agent.buffer == [] and agent.update_log[0]["samples"] == 8


def test_save_and_load_gives_same_policy(tmp_path):
    agent = learner()
    fill(agent)
    agent.update()
    agent.save(tmp_path / "m")
    again = MAPPOLearner.load(tmp_path / "m")
    x = torch.ones(1, 5)
    assert torch.equal(agent.value(x), again.value(x))


@pytest.mark.parametrize("algo", ["ppo", "mappo", "single", "fs_only", "aug_only", "random"])
def test_every_configuration_trains_on_the_environment(algo, tmp_path):
    env = small_env()
    team = make_team(algo, env, 0, {}, None)
    rows = train(env, team, 2, 0)
    assert len(rows) == 2 and all(np.isfinite(r["cumulative_reward"]) for r in rows)
    if algo == "fs_only":
        assert rows[-1]["synthetic_samples"] == 0
    if algo == "aug_only":
        assert rows[-1]["selected_features"] == 4
    team.save(str(tmp_path / algo))


def test_joint_action_encoding_round_trip():
    env = small_env()
    team = make_team("single", env, 0, {}, None)
    for joint in range(env.n_feature_actions * env.n_augmentation_actions):
        assert team.encode(team.decode(joint)) == joint


def test_row_cap_keeps_rare_class():
    X = np.arange(10100).reshape(-1, 1)
    y = np.array([0] * 10000 + [1] * 100)
    _, capped = cap_training_rows(X, y, 2000, 0)
    assert (capped == 1).sum() == 100 and len(capped) == 2000


def test_tuning_trials_start_with_defaults_and_are_unique():
    trials = sample_trials(SPACE["mappo"], 6)
    assert trials[0] == {} and len({json.dumps(t, default=str) for t in trials}) == 6


def test_paired_differences():
    import pandas as pd
    frame = pd.DataFrame({"dataset": "d", "seed": [1, 2, 1, 2],
                          "algorithm": ["mappo", "mappo", "single", "single"],
                          "test_macro_f1": [0.9, 0.8, 0.8, 0.8]})
    row = paired(frame).iloc[0]
    assert (row["wins"], row["ties"], row["losses"]) == (1, 1, 0)


def test_augmentation_table_rows(tmp_path):
    record = {"episode": 0, "step": 0, "dataset": "wdbc", "reward": 0.5,
              "info": {"target_class": 1, "augmentation_method": "SMOTE",
                       "nominal_amount": 10, "effective_amount": 8, "macro_f1": 0.9}}
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps(record) + "\n{half")
    row = read_rows(path)["rows"][0]
    assert (row["class"], row["method"], row["added"], row["reward"]) == ("Malignant", "SMOTE", 8, 0.5)
