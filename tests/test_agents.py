"""Unit tests for the action spaces and the two agents.

Run with either:
    python -m tests.test_agents
    python -m pytest tests/test_agents.py
"""

import json
import math
import os
import tempfile

import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.agents import (
    AGENT_KEYS,
    AgentTeam,
    AugmentationAgent,
    FeatureSelectionAgent,
    RandomMaskedLearner,
)
from src.environment import action_space as A
from src.environment.joint_environment import FeatureAugmentationEnv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def expect(exception_type, function, *args, **kwargs):

    try:

        function(*args, **kwargs)

    except exception_type as error:

        return error

    raise AssertionError(f"{exception_type.__name__} was not raised")


def cancer_env(light_mode=True):
    """30 features, 2 classes, class budgets [115, 0]."""

    X, y = load_breast_cancer(return_X_y=True)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return FeatureAugmentationEnv(
        X_train, y_train, X_val, y_val, light_mode=light_mode
    )


def three_class_env():
    """5 features, 3 classes, budgets [0, 25, 35]."""

    rng = np.random.default_rng(2)

    X = rng.normal(size=(90, 5))

    y = np.repeat([0, 1, 2], [50, 25, 15])

    return FeatureAugmentationEnv(X, y, X, y, light_mode=True)


def four_class_env():
    """6 features, 4 classes, budgets [0, 20, 30, 40]."""

    rng = np.random.default_rng(4)

    X = rng.normal(size=(110, 6))

    y = np.repeat([0, 1, 2, 3], [50, 30, 20, 10])

    return FeatureAugmentationEnv(X, y, X, y, light_mode=True)


ENV_MAKERS = (cancer_env, three_class_env, four_class_env)


class RecordingLearner:
    """Random learner that records everything it is asked or told."""

    def __init__(self, seed=0):

        self.inner = RandomMaskedLearner(seed)

        self.selections, self.transitions = [], []

        self.episodes_ended, self.saved = 0, []

    def select_action(self, state, action_mask, *, explore=True):

        self.selections.append((state.copy(), action_mask.copy(), explore))

        return self.inner.select_action(state, action_mask, explore=explore)

    def observe(self, *transition):

        self.transitions.append(transition)

    def end_episode(self):

        self.episodes_ended += 1

    def save(self, path):

        self.saved.append(path)


class FixedLearner(RecordingLearner):
    """Always answers with ``value`` (to test the agent's safety checks)."""

    def __init__(self, value):

        super().__init__()

        self.value = value

    def select_action(self, state, action_mask, *, explore=True):

        return self.value


def run_episode(env, team, seed=0, explore=True):
    """The shared loop of spec section 8. Returns the list of steps."""

    states, info = env.reset(seed=seed)

    steps, done = [], False

    while not done:

        masks = info["action_masks"]

        actions = team.select_actions(states, masks, explore=explore)

        next_states, reward, terminated, truncated, next_info = env.step(actions)

        team.observe(states, masks, actions, reward, next_states,
                     next_info["action_masks"], terminated, truncated)

        steps.append({"states": states, "masks": masks, "actions": actions,
                      "reward": reward, "info_before": info,
                      "info_after": next_info,
                      "terminated": terminated, "truncated": truncated})

        states, info = next_states, next_info

        done = terminated or truncated

    team.end_episode()

    return steps


# ---------------------------------------------------------------------------
# Action spaces
# ---------------------------------------------------------------------------

def test_feature_action_space():

    space = A.FeatureActionSpace(30)

    assert space.n_actions == 31
    assert space.noop_action == 30
    assert space.is_noop(30) and not space.is_noop(0)

    assert space.decode(0) == A.FeatureAction("toggle", 0)
    assert space.decode(29) == A.FeatureAction("toggle", 29)
    assert space.decode(30) == A.FeatureAction("noop", None)
    assert space.decode(np.int64(5)).feature_index == 5

    assert space.encode_toggle(7) == 7

    for bad in (-1, 31, 1.5, True, None):

        expect((ValueError, TypeError), space.decode, bad)

    for bad in (-1, 30, 2.5, True):

        expect(ValueError, space.encode_toggle, bad)

    expect(ValueError, A.FeatureActionSpace, 0)


def test_augmentation_action_space_follows_the_spec_formula():

    methods = ["SMOTE", "ADASYN", "ROS", "Gaussian"]

    ratios = [0.05, 0.10, 0.20]

    space = A.AugmentationActionSpace(3, methods, ratios)

    M, K = 4, 3

    assert space.n_actions == 3 * M * K + 1 == 37
    assert space.noop_action == 36

    for action in range(36):

        class_index, remainder = divmod(action, M * K)
        method_index, amount_index = divmod(remainder, K)

        decoded = space.decode(action)

        assert (decoded.class_index, decoded.method_index,
                decoded.amount_index) == (class_index, method_index, amount_index)

        assert decoded.method == methods[method_index]
        assert decoded.ratio == ratios[amount_index]

        # encode is the exact inverse of decode
        assert space.encode(class_index, method_index, amount_index) == action

    assert len({space.encode(c, m, a) for c in range(3)
                for m in range(4) for a in range(3)}) == 36


def test_noop_is_checked_before_decoding():

    space = A.AugmentationActionSpace(2)

    # By the formula the No-op ID (24) would be class 2 of 2 classes, which
    # does not exist; it must decode to None instead of failing.
    assert space.decode(space.noop_action) is None
    assert space.is_noop(24)

    assert space.decode(23).class_index == 1


def test_default_methods_and_ratios_come_from_the_config():

    from configs import config

    space = A.AugmentationActionSpace(2)

    assert list(space.methods) == list(config.AUGMENTATION_METHODS)
    assert list(space.ratios) == list(config.AUGMENTATION_RATIOS)


def test_augmentation_action_space_rejects_invalid_input():

    space = A.AugmentationActionSpace(2)

    for bad in (-1, 25, 0.5, True):

        expect(ValueError, space.decode, bad)

    expect(ValueError, space.encode, 2, 0, 0)       # class out of range
    expect(ValueError, space.encode, 0, 4, 0)       # method out of range
    expect(ValueError, space.encode, 0, 0, 3)       # amount out of range
    expect(ValueError, space.encode, 0, 0, -1)
    expect(ValueError, A.AugmentationActionSpace, 0)
    expect(ValueError, A.AugmentationActionSpace, 2, [], [0.1])
    expect(ValueError, A.AugmentationActionSpace, 2, ["ROS"], [])


def test_action_spaces_agree_with_the_environment_for_every_action():

    for make_env in ENV_MAKERS:

        env = make_env()

        feature = A.FeatureActionSpace.from_env(env)
        augmentation = A.AugmentationActionSpace.from_env(env)

        assert feature.n_actions == env.n_feature_actions
        assert augmentation.n_actions == env.n_augmentation_actions

        amounts = A.nominal_amounts(env.total_budget, env.augmentation_ratios)

        assert amounts == env.augmentation_amounts

        for action in range(env.n_augmentation_actions):

            expected = env._decode_augmentation_action(action)

            mine = augmentation.decode(action)

            if expected is None:

                assert mine is None and action == augmentation.noop_action

                continue

            label, method, amount = expected

            assert env.classes[mine.class_index] == label
            assert mine.method == method
            assert amounts[mine.amount_index] == amount


def test_from_env_detects_a_mismatch():

    env = cancer_env()

    env.n_augmentation_actions += 1

    expect(ValueError, A.AugmentationActionSpace.from_env, env)

    env.n_feature_actions += 1

    expect(ValueError, A.FeatureActionSpace.from_env, env)


def test_budget_and_amount_formulas():

    assert A.class_budgets([170, 285]).tolist() == [115, 0]
    assert A.class_budgets([10, 40, 25]).tolist() == [30, 0, 15]

    assert A.nominal_amounts(115) == [6, 12, 23]        # ceil(5.75), ceil(11.5), ceil(23)
    assert A.nominal_amounts(7) == [1, 1, 2]            # never below 1
    assert A.nominal_amounts(0) == [0, 0, 0]            # nothing to add
    assert A.nominal_amounts(100, [0.5]) == [50]

    assert A.effective_amount(12, 100, 100) == 12
    assert A.effective_amount(12, 5, 100) == 5          # global budget limits
    assert A.effective_amount(12, 100, 3) == 3          # class budget limits
    assert A.effective_amount(12, 0, 100) == 0
    assert A.effective_amount(12, -4, 100) == 0         # never negative


def test_effective_amount_matches_the_environment():

    env = cancer_env()

    env.reset(seed=0)

    rng = np.random.default_rng(0)

    for _ in range(30):

        env.remaining_budget = int(rng.integers(0, 120))
        env.remaining_class_budgets[0] = int(rng.integers(0, 120))

        for nominal in env.augmentation_amounts:

            assert A.effective_amount(
                nominal, env.remaining_budget, env.remaining_class_budgets[0]
            ) == env._get_effective_amount(env.classes[0], nominal)


# ---------------------------------------------------------------------------
# Agent definitions
# ---------------------------------------------------------------------------

def test_agent_sizes_match_the_environment_spaces():

    for make_env in ENV_MAKERS:

        env = make_env()

        team = AgentTeam.from_env(env)

        for key, agent in team.agents.items():

            assert agent.key == key
            assert agent.state_dim == env.observation_space[key].shape[0]
            assert agent.n_actions == env.action_space[key].n
            assert agent.noop_action == agent.n_actions - 1

        assert tuple(team.agents) == AGENT_KEYS


def test_agent_spec_is_complete_and_consistent():

    env = cancer_env()

    team = AgentTeam.from_env(env)

    for agent in team.agents.values():

        spec = agent.spec()

        assert spec["role"] and spec["local_objective"]
        assert spec["state_dim"] == sum(b["size"] for b in spec["state_blocks"])
        assert all(b["meaning"] for b in spec["state_blocks"])

        ends = [b["stop"] for b in spec["state_blocks"]]
        starts = [b["start"] for b in spec["state_blocks"]]

        assert starts == [0] + ends[:-1]                       # contiguous

        json.dumps(spec)                                       # serialisable

    feature = team.feature_agent.spec()

    assert [b["name"] for b in feature["state_blocks"] if b["xai"]] == ["shap"]
    assert feature["state_dim"] == 122 and feature["n_actions"] == 31

    augmentation = team.augmentation_agent.spec()

    assert [b["name"] for b in augmentation["state_blocks"] if b["xai"]] == [
        "weak_region"
    ]
    assert augmentation["state_dim"] == 9 and augmentation["n_actions"] == 25
    assert augmentation["methods"] == ["SMOTE", "ADASYN", "ROS", "Gaussian"]
    assert augmentation["amount_ratios"] == [0.05, 0.1, 0.2]


def test_constructor_validation():

    expect(ValueError, FeatureSelectionAgent, 4, 2, None, ["a", "b"])
    expect(ValueError, AugmentationAgent, 2, class_labels=[0])

    expect(TypeError, FeatureSelectionAgent, 4, 2, object())


# ---------------------------------------------------------------------------
# select_action: the agent's safety net around a learner
# ---------------------------------------------------------------------------

def test_agent_without_a_learner_cannot_act():

    env = cancer_env()

    states, info = env.reset(seed=0)

    agent = FeatureSelectionAgent.from_env(env)

    expect(RuntimeError, agent.select_action,
           states["feature_agent"], info["action_masks"]["feature_agent"])

    expect(RuntimeError, agent.end_episode)
    expect(RuntimeError, agent.save, "x")


def test_random_learner_only_chooses_valid_actions():

    env = cancer_env()

    team = AgentTeam.from_env(
        env, RandomMaskedLearner(1), RandomMaskedLearner(2)
    )

    chosen = {key: set() for key in AGENT_KEYS}

    for seed in range(3):

        for step in run_episode(env, team, seed):

            for key in AGENT_KEYS:

                action = step["actions"][key]

                assert step["masks"][key][action]

                chosen[key].add(action)

    # The learners really explored: several different actions were taken.
    assert len(chosen["feature_agent"]) > 3
    assert len(chosen["augmentation_agent"]) > 3


def test_a_learner_returning_a_masked_action_is_caught():

    env = cancer_env()

    states, info = env.reset(seed=0)

    mask = info["action_masks"]["augmentation_agent"]

    masked = int(np.flatnonzero(~mask)[0])             # class 1 has no budget

    agent = AugmentationAgent.from_env(env, FixedLearner(masked))

    error = expect(ValueError, agent.select_action,
                   states["augmentation_agent"], mask)

    assert "masked" in str(error)


def test_a_learner_returning_a_malformed_action_is_caught():

    env = cancer_env()

    states, info = env.reset(seed=0)

    state = states["feature_agent"]

    mask = info["action_masks"]["feature_agent"]

    for bad in (-1, 31, 2.0, True, None, "3"):

        agent = FeatureSelectionAgent.from_env(env, FixedLearner(bad))

        expect(ValueError, agent.select_action, state, mask)

    # NumPy integers are accepted and returned as plain ints.
    agent = FeatureSelectionAgent.from_env(env, FixedLearner(np.int64(4)))

    action = agent.select_action(state, mask)

    assert action == 4 and type(action) is int


def test_state_and_mask_validation():

    env = cancer_env()

    states, info = env.reset(seed=0)

    agent = FeatureSelectionAgent.from_env(env, RandomMaskedLearner(0))

    state = states["feature_agent"]

    mask = info["action_masks"]["feature_agent"]

    assert 0 <= agent.select_action(state, mask) <= 30

    expect(ValueError, agent.select_action, state[:-1], mask)           # shape
    expect(ValueError, agent.select_action, state * 2 + 1, mask)        # range

    nan_state = state.copy()
    nan_state[3] = np.nan

    expect(ValueError, agent.select_action, nan_state, mask)

    expect(ValueError, agent.select_action, state, mask[:-1])           # shape
    expect(ValueError, agent.select_action, state, mask.astype(int))    # dtype
    expect(ValueError, agent.select_action, state, np.zeros_like(mask)) # none valid


def test_select_action_passes_float32_state_and_explore_flag():

    env = cancer_env()

    states, info = env.reset(seed=0)

    learner = RecordingLearner()

    agent = FeatureSelectionAgent.from_env(env, learner)

    agent.select_action(states["feature_agent"].astype(np.float64),
                        info["action_masks"]["feature_agent"], explore=False)

    state, mask, explore = learner.selections[0]

    assert state.dtype == np.float32 and mask.dtype == bool
    assert explore is False


# ---------------------------------------------------------------------------
# observe / end_episode / save
# ---------------------------------------------------------------------------

def test_observe_validates_and_passes_the_transition_on():

    env = cancer_env()

    states, info = env.reset(seed=0)

    actions = {"feature_agent": 2, "augmentation_agent": 6}

    next_states, reward, terminated, truncated, next_info = env.step(actions)

    learner = RecordingLearner()

    agent = AugmentationAgent.from_env(env, learner)

    args = (states["augmentation_agent"], info["action_masks"]["augmentation_agent"],
            6, reward, next_states["augmentation_agent"],
            next_info["action_masks"]["augmentation_agent"],
            terminated, truncated)

    agent.observe(*args)

    (state, mask, action, rew, next_state, next_mask, term, trunc), = learner.transitions

    assert action == 6 and rew == float(reward)
    assert state.dtype == np.float32 and next_state.dtype == np.float32
    assert mask.dtype == bool and next_mask.dtype == bool
    assert term is False and trunc is False

    # The action must have been VALID in the mask it was taken with.
    masked = int(np.flatnonzero(~info["action_masks"]["augmentation_agent"])[0])

    bad = list(args)
    bad[2] = masked

    expect(ValueError, agent.observe, *bad)

    for bad_reward in (float("nan"), float("inf")):

        bad = list(args)
        bad[3] = bad_reward

        expect(ValueError, agent.observe, *bad)

    assert len(learner.transitions) == 1                # nothing bad got through


def test_end_episode_and_save_delegate_to_the_learner():

    env = cancer_env()

    learner = RecordingLearner()

    agent = FeatureSelectionAgent.from_env(env, learner)

    agent.end_episode()
    agent.save("somewhere/model")

    assert learner.episodes_ended == 1
    assert learner.saved == ["somewhere/model"]


def test_random_learner_save_writes_a_json_reference():

    with tempfile.TemporaryDirectory() as folder:

        path = os.path.join(folder, "nested", "random.json")

        RandomMaskedLearner(seed=5).save(path)

        with open(path, encoding="utf-8") as handle:

            assert json.load(handle) == {
                "learner": "RandomMaskedLearner", "seed": 5
            }


def test_random_learner_is_reproducible_for_a_seed():

    mask = np.ones(10, dtype=bool)
    mask[[2, 5]] = False

    def sequence(seed):

        learner = RandomMaskedLearner(seed)

        return [learner.select_action(None, mask) for _ in range(40)]

    assert sequence(3) == sequence(3)
    assert sequence(3) != sequence(4)
    assert not {2, 5} & set(sequence(3))


# ---------------------------------------------------------------------------
# Describing actions
# ---------------------------------------------------------------------------

def test_feature_agent_describes_actions():

    names = [f"f{i}" for i in range(4)]

    agent = FeatureSelectionAgent(4, 2, feature_names=names)

    noop = agent.describe_action(4)

    assert noop["kind"] == "noop" and noop["feature_index"] is None

    mask = np.array([True, False, True, True])

    drop = agent.describe_action(0, mask)
    restore = agent.describe_action(1, mask)
    toggle = agent.describe_action(2)

    assert drop["kind"] == "drop" and drop["text"] == "Drop feature 0 (f0)"
    assert restore["kind"] == "restore" and restore["feature_name"] == "f1"
    assert toggle["kind"] == "toggle" and toggle["text"] == "Toggle feature 2 (f2)"

    # Without names the text has no parenthesis.
    assert FeatureSelectionAgent(4, 2).describe_action(0, mask)["text"] == "Drop feature 0"

    expect(ValueError, agent.describe_action, 5)
    expect(ValueError, agent.describe_action, 0, mask[:-1])

    json.dumps([noop, drop, restore, toggle])


def test_augmentation_agent_describes_actions():

    agent = AugmentationAgent(2)

    noop = agent.describe_action(agent.noop_action)

    assert noop["kind"] == "noop" and noop["method"] is None
    assert noop["effective_amount"] == 0

    # action 7 = class 0, ROS (method 2), amount 1 (10%)
    result = agent.describe_action(7, effective_amount=12)

    assert result["kind"] == "augment"
    assert (result["class_label"], result["method"], result["amount_ratio"]) == (0, "ROS", 0.10)
    assert result["effective_amount"] == 12
    assert result["text"] == (
        "Augment class 0 with ROS (budget share 10%), adding 12 samples"
    )

    # Without the effective amount the text does not claim a count.
    assert "adding" not in agent.describe_action(7)["text"]

    # Class labels are used, not class indices.
    labelled = AugmentationAgent(2, class_labels=[3, 7])

    assert labelled.describe_action(12)["class_label"] == 7

    expect(ValueError, agent.describe_action, 25)

    json.dumps([noop, result])


# ---------------------------------------------------------------------------
# The team and the shared loop
# ---------------------------------------------------------------------------

def test_team_requires_exactly_the_two_agent_keys():

    env = cancer_env()

    team = AgentTeam.from_env(env, RandomMaskedLearner(0), RandomMaskedLearner(0))

    states, info = env.reset(seed=0)

    masks = info["action_masks"]

    expect(ValueError, team.select_actions, {"feature_agent": states["feature_agent"]}, masks)

    expect(ValueError, team.select_actions, states,
           {**masks, "extra": masks["feature_agent"]})


def test_team_selects_both_actions_from_the_same_snapshot():

    env = cancer_env()

    feature_learner, augmentation_learner = RecordingLearner(1), RecordingLearner(2)

    team = AgentTeam.from_env(env, feature_learner, augmentation_learner)

    states, info = env.reset(seed=0)

    actions = team.select_actions(states, info["action_masks"], explore=False)

    # Each learner was asked exactly once, with its own state and mask.
    for key, learner in (("feature_agent", feature_learner),
                         ("augmentation_agent", augmentation_learner)):

        (state, mask, explore), = learner.selections

        assert np.array_equal(state, states[key])
        assert np.array_equal(mask, info["action_masks"][key])
        assert explore is False

    # The joint action can go straight into the environment.
    assert set(actions) == set(AGENT_KEYS)

    env.step(actions)


def test_shared_reward_reaches_both_learners_exactly_once_per_step():

    for make_env in ENV_MAKERS:

        env = make_env()

        feature_learner = RecordingLearner(1)
        augmentation_learner = RecordingLearner(2)

        team = AgentTeam.from_env(env, feature_learner, augmentation_learner)

        steps = run_episode(env, team, seed=0)

        for learner in (feature_learner, augmentation_learner):

            assert len(learner.transitions) == len(steps)       # once per step
            assert learner.episodes_ended == 1

        for step, f, a in zip(steps, feature_learner.transitions,
                              augmentation_learner.transitions):

            assert f[3] == a[3] == float(step["reward"])         # shared reward
            assert f[6:] == a[6:] == (step["terminated"], step["truncated"])

            assert f[2] == step["actions"]["feature_agent"]
            assert a[2] == step["actions"]["augmentation_agent"]

            # Every stored action was valid in the mask it was taken with.
            assert f[1][f[2]] and a[1][a[2]]


def test_team_descriptions_match_what_the_environment_did():

    env = cancer_env()

    team = AgentTeam.from_env(
        env, RandomMaskedLearner(3), RandomMaskedLearner(4),
        feature_names=[f"f{i}" for i in range(30)]
    )

    for step in run_episode(env, team, seed=1):

        before, after = step["info_before"], step["info_after"]

        described = team.describe_actions(
            step["actions"],
            feature_mask_before=before["feature_mask"],
            effective_amount=after["effective_amount"]
        )

        feature = described["feature_agent"]

        changed = np.flatnonzero(before["feature_mask"] != after["feature_mask"])

        if feature["kind"] == "noop":

            assert len(changed) == 0

        else:

            assert changed.tolist() == [feature["feature_index"]]

            # "drop" means the feature was kept before and is gone now.
            assert (feature["kind"] == "drop") == (not after["feature_mask"][changed[0]])

        augmentation = described["augmentation_agent"]

        if augmentation["kind"] == "noop":

            assert after["augmentation_method"] is None
            assert after["samples_added"] == 0

        else:

            assert augmentation["class_label"] == after["target_class"]
            assert augmentation["method"] == after["augmentation_method"]
            assert augmentation["effective_amount"] == after["samples_added"]


def test_team_is_reproducible_with_seeded_learners():

    def actions(seed):

        env = cancer_env()

        team = AgentTeam.from_env(
            env, RandomMaskedLearner(seed), RandomMaskedLearner(seed + 1)
        )

        return [s["actions"] for s in run_episode(env, team, seed=7)]

    assert actions(10) == actions(10)
    assert actions(10) != actions(11)


def test_team_save_writes_both_agents():

    env = cancer_env()

    team = AgentTeam.from_env(env, RandomMaskedLearner(1), RandomMaskedLearner(2))

    with tempfile.TemporaryDirectory() as folder:

        target = os.path.join(folder, "run1")

        team.save(target)

        assert sorted(os.listdir(target)) == ["augmentation_agent", "feature_agent"]


def test_environment_requires_labels_encoded_from_0_to_c_minus_1():
    """Why the agents can treat class indices and class labels as the same.

    The environment (data contract) refuses any other encoding, so the labels
    an agent sees are always 0 .. C-1.
    """

    rng = np.random.default_rng(4)

    X = rng.normal(size=(60, 4))

    y = np.array([3] * 40 + [7] * 20)

    expect(ValueError, FeatureAugmentationEnv, X, y, X, y, light_mode=True)

    env = three_class_env()

    assert AugmentationAgent.from_env(env).class_labels == [0, 1, 2]


def test_multiclass_team_runs_a_full_episode():

    env = three_class_env()

    team = AgentTeam.from_env(env, RandomMaskedLearner(5), RandomMaskedLearner(6))

    steps = run_episode(env, team, seed=3)

    targets = {s["info_after"]["target_class"] for s in steps} - {None}

    assert targets <= {1, 2}                    # class 0 is the majority

    assert targets                              # something was augmented

    for step in steps:

        assert env.observation_space.contains(step["states"])


# ---------------------------------------------------------------------------
# Phase 3 helper: the No-XAI-state ablation
# ---------------------------------------------------------------------------

def test_xai_blocks_can_be_removed_from_the_agent_state():

    env = cancer_env()

    team = AgentTeam.from_env(env)

    states, _ = env.reset(seed=0)

    feature = team.feature_agent

    assert feature.xai_blocks == ("shap",)
    assert feature.state_dim_without_xai == 122 - 60 == 62

    reduced = feature.state_without_xai(states["feature_agent"])

    assert reduced.shape == (62,)

    zeroed = feature.zero_xai(states["feature_agent"])

    assert zeroed.shape == (122,)
    assert not zeroed[feature.state_layout["shap"]].any()

    augmentation = team.augmentation_agent

    assert augmentation.state_dim_without_xai == 9 - 2 == 7

    assert augmentation.state_without_xai(
        states["augmentation_agent"]
    ).shape == (7,)

    # Batches work for replay buffers.
    assert feature.state_without_xai(np.tile(states["feature_agent"], (4, 1))).shape == (4, 62)


# ---------------------------------------------------------------------------
# Script runner (the project's tests are normally run with ``python -m``)
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    tests = [
        (name, fn) for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]

    for name, fn in tests:

        fn()

        print(f"PASS  {name}")

    print(f"\nAll {len(tests)} agent tests passed!")
