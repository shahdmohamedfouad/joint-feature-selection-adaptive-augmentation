"""Unit tests for src/evaluation/baselines.py.

Run with either:
    python -m tests.test_baselines
    python -m pytest tests/test_baselines.py
"""

import json
import os
import tempfile

import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from src.evaluation import baselines_member4 as B
from src.feature_selection.selector import candidate_ks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def expect(exception_type, function, *args, **kwargs):

    try:

        function(*args, **kwargs)

    except exception_type as error:

        return error

    raise AssertionError(f"{exception_type.__name__} was not raised")


_CACHE = {}


def cancer_data(seed=42):
    """Breast Cancer 70/15/15 split (cached: the data never changes)."""

    if seed not in _CACHE:

        X, y = load_breast_cancer(return_X_y=True)

        _CACHE[seed] = B.quick_split(X, y, seed)

    return {key: value for key, value in _CACHE[seed].items()}


def three_class_data(sizes=(60, 30, 20), seed=0):
    """3 well-separated-ish Gaussian classes, 6 features."""

    rng = np.random.default_rng(seed)

    def make(counts):

        X = np.vstack([
            rng.normal(loc=3 * c, scale=1.5, size=(n, 6))
            for c, n in enumerate(counts)
        ])

        y = np.repeat(np.arange(len(counts)), counts)

        return X, y

    X_train, y_train = make(sizes)
    X_val, y_val = make((12, 8, 6))
    X_test, y_test = make((12, 8, 6))

    return {"X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test}


def singleton_data():
    """Class 0 has ONE training row (SMOTE/ADASYN/Gaussian cannot run for it)."""

    rng = np.random.default_rng(1)

    def make(counts):

        X = np.vstack([
            rng.normal(loc=4 * c, scale=1.0, size=(n, 5))
            for c, n in enumerate(counts)
        ])

        return X, np.repeat(np.arange(len(counts)), counts)

    X_train, y_train = make((1, 40, 25))
    X_val, y_val = make((3, 10, 8))
    X_test, y_test = make((3, 10, 8))

    return {"X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_compute_metrics_hand_computed_binary():

    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0])
    y_prob = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8],
                       [0.3, 0.7], [0.6, 0.4]])

    m = B.compute_metrics(y_true, y_pred, y_prob, [0, 1])

    # recalls: class 0 = 1/2, class 1 = 2/3
    assert np.isclose(m["balanced_accuracy"], (0.5 + 2 / 3) / 2)
    assert np.isclose(m["g_mean"], np.sqrt(0.5 * 2 / 3))
    # F1: class 0 -> P 1/2, R 1/2 = 1/2 ; class 1 -> P 2/3, R 2/3 = 2/3
    assert np.isclose(m["macro_f1"], (0.5 + 2 / 3) / 2)
    assert 0.0 <= m["auc_pr"] <= 1.0


def test_compute_metrics_perfect_and_worst_cases():

    y = np.array([0, 0, 1, 1, 2, 2])

    perfect = np.eye(3)[y]

    m = B.compute_metrics(y, y, perfect, [0, 1, 2])

    assert all(np.isclose(m[k], 1.0) for k in B.METRIC_NAMES)

    # Every prediction wrong -> every recall 0 -> G-mean 0.
    wrong = (y + 1) % 3

    m = B.compute_metrics(y, wrong, np.eye(3)[wrong], [0, 1, 2])

    assert m["macro_f1"] == 0.0
    assert m["balanced_accuracy"] == 0.0
    assert m["g_mean"] == 0.0


def test_compute_metrics_rejects_wrong_probability_shape():

    expect(ValueError, B.compute_metrics,
           np.array([0, 1]), np.array([0, 1]), np.zeros((2, 3)), [0, 1])


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def test_quick_split_sizes_stratification_and_scaling():

    data = cancer_data()

    n = sum(len(data[k]) for k in ("y_train", "y_val", "y_test"))

    assert n == 569
    assert abs(len(data["y_train"]) / n - 0.70) < 0.01
    assert abs(len(data["y_val"]) / n - 0.15) < 0.01

    overall = np.mean(load_breast_cancer().target)

    for key in ("y_train", "y_val", "y_test"):

        assert abs(np.mean(data[key]) - overall) < 0.03         # stratified

    # Scaler is fitted on the training rows only.
    assert np.allclose(data["X_train"].mean(axis=0), 0, atol=1e-9)
    assert np.allclose(data["X_train"].std(axis=0), 1, atol=1e-9)
    assert not np.allclose(data["X_test"].mean(axis=0), 0, atol=1e-9)


def test_invalid_data_and_names_are_rejected():

    data = cancer_data()

    missing = dict(data)
    del missing["X_test"]

    expect(ValueError, B.run_baseline, "ROS", missing, 42, True)

    # Test set missing a class that exists in training.
    bad = dict(data)
    keep = data["y_test"] == 1
    bad["X_test"], bad["y_test"] = data["X_test"][keep], data["y_test"][keep]

    expect(ValueError, B.run_baseline, "ROS", bad, 42, True)

    expect(ValueError, B.run_baseline, "Random Guess", data, 42, True)


# ---------------------------------------------------------------------------
# The seven baselines
# ---------------------------------------------------------------------------

def test_baseline_names_follow_the_project_plan():

    assert B.BASELINE_NAMES == (
        "No Augmentation", "ROS", "SMOTE", "ADASYN",
        "Mutual Information", "RFE", "Select-then-Augment",
    )


def test_every_baseline_runs_and_reports_a_consistent_result():

    data = cancer_data()

    n_features = data["X_train"].shape[1]

    for name in B.BASELINE_NAMES:

        r = B.run_baseline(name, data, seed=42, light_mode=True)

        assert r["baseline"] == name
        assert r["n_features"] == n_features
        assert len(r["feature_mask"]) == n_features
        assert r["selected_features"] == sum(r["feature_mask"])
        assert 2 <= r["selected_features"] <= n_features

        for split in ("val", "test"):

            assert set(r[split]) == set(B.METRIC_NAMES)
            assert all(0.0 <= v <= 1.0 for v in r[split].values()), (name, split)

        assert r["fit_time"] >= 0
        assert r["total_time"] >= r["fit_time"]
        assert r["skipped_classes"] == {}

        # The whole result can be written as JSON.
        json.dumps(r)


def test_augmentation_baselines_balance_the_classes_with_the_env_budget():

    data = cancer_data()

    counts = np.bincount(data["y_train"])

    majority, gap = counts.max(), counts.max() - counts

    none = B.run_baseline("No Augmentation", data, 42, True)

    assert none["samples_added"] == 0
    assert none["selected_features"] == data["X_train"].shape[1]
    assert none["train_class_counts"] == {0: int(counts[0]), 1: int(counts[1])}

    for name in ("ROS", "SMOTE", "ADASYN"):

        r = B.run_baseline(name, data, 42, True)

        assert r["samples_added"] == int(gap.sum()), name
        assert r["augmentation_method"] == name
        assert r["selected_features"] == data["X_train"].shape[1]
        assert r["train_class_counts"] == {0: int(majority), 1: int(majority)}


def test_feature_selection_baselines_choose_k_from_the_candidates():

    data = cancer_data()

    ks = candidate_ks(data["X_train"].shape[1])

    for name, selector in (("Mutual Information", "MI"), ("RFE", "RFE")):

        r = B.run_baseline(name, data, 42, True)

        assert r["selector"] == selector
        assert r["samples_added"] == 0
        assert r["augmentation_method"] is None
        assert sorted(r["k_candidates"]) == ks
        assert r["selected_features"] in ks

        # The chosen k has the best validation Macro-F1 (ties -> smaller k).
        best = max(r["k_candidates"].values())

        winners = [k for k, v in r["k_candidates"].items() if v == best]

        assert r["selected_features"] == min(winners)


def test_select_then_augment_selects_first_then_augments_in_that_space():

    data = cancer_data()

    r = B.run_baseline("Select-then-Augment", data, 42, True)

    assert r["selector"] == "MI" and r["augmentation_method"] == "SMOTE"
    assert r["selected_features"] < data["X_train"].shape[1]
    assert r["samples_added"] > 0

    counts = np.bincount(data["y_train"])

    assert r["train_class_counts"] == {0: int(counts.max()), 1: int(counts.max())}

    # Variants can be requested explicitly.
    v = B.run_baseline("Select-then-Augment", data, 42, True,
                       selector="RFE", method="ROS")

    assert v["selector"] == "RFE" and v["augmentation_method"] == "ROS"


def test_baseline_metrics_match_an_independent_recomputation():
    """Re-train a Random Forest by hand on the reported columns."""

    data = cancer_data()

    for name in ("No Augmentation", "Mutual Information", "RFE"):

        r = B.run_baseline(name, data, 42, light_mode=False)

        mask = np.array(r["feature_mask"])

        forest = RandomForestClassifier(
            n_estimators=50, random_state=42, n_jobs=1
        ).fit(data["X_train"][:, mask], data["y_train"])

        for split, X, y in (("val", data["X_val"], data["y_val"]),
                            ("test", data["X_test"], data["y_test"])):

            expected = f1_score(y, forest.predict(X[:, mask]), average="macro")

            assert np.isclose(r[split]["macro_f1"], expected), (name, split)


def test_results_are_reproducible_for_a_fixed_seed():

    data = cancer_data()

    for name in B.BASELINE_NAMES:

        a = B.run_baseline(name, data, 7, True)
        b = B.run_baseline(name, data, 7, True)

        for key in ("feature_mask", "val", "test", "train_class_counts",
                    "samples_added", "k_candidates"):

            assert a[key] == b[key], (name, key)


# ---------------------------------------------------------------------------
# No leakage from the test set
# ---------------------------------------------------------------------------

def test_test_data_never_influences_feature_or_k_selection():
    """Replace the test set with unrelated data: choices must not change."""

    data = cancer_data()

    other = dict(data)

    rng = np.random.default_rng(0)

    other["X_test"] = rng.normal(size=data["X_test"].shape)
    other["y_test"] = data["y_test"][::-1].copy()

    for name in ("Mutual Information", "RFE", "Select-then-Augment"):

        a = B.run_baseline(name, data, 42, True)
        b = B.run_baseline(name, other, 42, True)

        assert a["feature_mask"] == b["feature_mask"], name
        assert a["k_candidates"] == b["k_candidates"], name
        assert a["val"] == b["val"], name
        assert a["test"] != b["test"], name          # test really was used last


# ---------------------------------------------------------------------------
# Infeasible methods: skipped and reported, never swapped for another method
# ---------------------------------------------------------------------------

def test_infeasible_class_is_skipped_not_replaced_by_ros():

    data = singleton_data()

    # class 0: 1 row (budget 39); class 1: 40 rows (majority); class 2: 25 (15)

    # SMOTE: class 0 is impossible (1 row). Class 2 works and is augmented.
    smote = B.run_baseline("SMOTE", data, 42, True)

    assert list(smote["skipped_classes"]) == [0]
    assert "at least 2" in smote["skipped_classes"][0]

    # Class 0 stayed at 1 row: no ROS fallback was used for it.
    assert smote["samples_added"] == 15
    assert smote["train_class_counts"] == {0: 1, 1: 40, 2: 40}

    # ADASYN: class 0 is impossible too. In addition the classes here are far
    # apart, so class 2 has no neighbour from another class (no hard region)
    # and ADASYN skips it as well, which is the toolbox rule working.
    adasyn = B.run_baseline("ADASYN", data, 42, True)

    assert sorted(adasyn["skipped_classes"]) == [0, 2]
    assert "at least 2" in adasyn["skipped_classes"][0]
    assert "other class" in adasyn["skipped_classes"][2]
    assert adasyn["samples_added"] == 0
    assert adasyn["train_class_counts"] == {0: 1, 1: 40, 2: 25}

    # ROS works for every class.
    ros = B.run_baseline("ROS", data, 42, True)

    assert ros["skipped_classes"] == {}
    assert ros["train_class_counts"] == {0: 40, 1: 40, 2: 40}
    assert ros["samples_added"] == 54


# ---------------------------------------------------------------------------
# Multi-class and the full run
# ---------------------------------------------------------------------------

def test_all_baselines_run_on_multiclass_data():

    data = three_class_data()

    for name in B.BASELINE_NAMES:

        r = B.run_baseline(name, data, 42, True)

        assert all(0.0 <= v <= 1.0 for v in r["test"].values()), name

    r = B.run_baseline("SMOTE", data, 42, True)

    assert r["train_class_counts"] == {0: 60, 1: 60, 2: 60}
    assert r["samples_added"] == 30 + 40


def test_run_all_baselines_returns_one_result_per_baseline_and_seed():

    data = three_class_data()

    results = B.run_all_baselines(
        data, seeds=(1, 2), names=("ROS", "RFE"), light_mode=True
    )

    assert [(r["baseline"], r["seed"]) for r in results] == [
        ("ROS", 1), ("ROS", 2), ("RFE", 1), ("RFE", 2)
    ]


# ---------------------------------------------------------------------------
# Summaries and saving
# ---------------------------------------------------------------------------

def fake_result(name, seed, f1, features=10):

    metrics = {m: f1 for m in B.METRIC_NAMES}

    return {"baseline": name, "seed": seed, "val": metrics, "test": metrics,
            "selected_features": features, "samples_added": 5,
            "fit_time": 0.1, "total_time": 0.2}


def test_summarise_results_mean_and_std():

    results = [fake_result("A", 1, 0.6), fake_result("A", 2, 0.8, 12),
               fake_result("B", 1, 0.5)]

    summary = B.summarise_results(results)

    assert list(summary) == ["A", "B"]                       # first-seen order

    mean, std = summary["A"]["macro_f1"]

    assert np.isclose(mean, 0.7) and np.isclose(std, 0.1)
    assert summary["A"]["selected_features"] == (11.0, 1.0)
    assert summary["B"]["macro_f1"] == (0.5, 0.0)

    table = B.format_results_table(summary)

    assert "Baseline" in table and "A" in table and "0.7000±0.1000" in table


def test_save_results_round_trip():

    data = three_class_data()

    results = B.run_all_baselines(data, seeds=(3,), names=("ROS",),
                                  light_mode=True)

    with tempfile.TemporaryDirectory() as folder:

        path = os.path.join(folder, "baselines.json")

        B.save_results(results, path)

        with open(path, encoding="utf-8") as handle:

            loaded = json.load(handle)

    assert loaded[0]["baseline"] == "ROS"
    assert loaded[0]["test"] == results[0]["test"]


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

    print(f"\nAll {len(tests)} baseline tests passed!")
