
import time
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif

from configs.config import N_ESTIMATORS, RANDOM_SEED
from src.evaluation.metrics import calculate_metrics


def _random_oversample(X, y, random_state=42):
    """
    Randomly oversample minority classes until all classes
    have the same number of samples as the majority class.
    """

    X = np.asarray(X)
    y = np.asarray(y)

    rng = np.random.default_rng(random_state)

    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()

    X_parts = [X]
    y_parts = [y]

    for cls, count in zip(classes, counts):
        if count < max_count:
            class_indices = np.where(y == cls)[0]

            extra_indices = rng.choice(
                class_indices,
                size=max_count - count,
                replace=True
            )

            X_parts.append(X[extra_indices])
            y_parts.append(y[extra_indices])

    X_resampled = np.vstack(X_parts)
    y_resampled = np.concatenate(y_parts)

    indices = rng.permutation(len(y_resampled))

    return X_resampled[indices], y_resampled[indices]


def _evaluate_model(model, X_train, y_train, X_eval, y_eval):
    """Train a model and calculate its evaluation metrics."""

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_eval)
    y_score = model.predict_proba(X_eval)

    execution_time = time.perf_counter() - start_time

    return calculate_metrics(
        y_true=y_eval,
        y_pred=y_pred,
        y_score=y_score,
        execution_time=execution_time
    )


def run_baselines(
    data,
    eval_split="val",
    random_state=RANDOM_SEED,
    n_estimators=N_ESTIMATORS,
    k_features=10
):
    """
    Run traditional ML baselines for comparison with RL agents.

    Args:
        data: Dictionary returned by load_dataset().
        eval_split: "val" or "test".
        random_state: Random seed.
        n_estimators: Number of Random Forest trees.
        k_features: Number of selected features.

    Returns:
        Dictionary containing metrics for each baseline.
    """

    if eval_split not in ("val", "test"):
        raise ValueError("eval_split must be 'val' or 'test'.")

    required_keys = [
        "X_train", "y_train",
        f"X_{eval_split}", f"y_{eval_split}"
    ]

    for key in required_keys:
        if key not in data:
            raise ValueError(f"Missing dataset key: {key}")

    X_train = np.asarray(data["X_train"], dtype=float)
    y_train = np.asarray(data["y_train"])
    X_eval = np.asarray(data[f"X_{eval_split}"], dtype=float)
    y_eval = np.asarray(data[f"y_{eval_split}"])

    if X_train.ndim != 2 or X_eval.ndim != 2:
        raise ValueError("Feature arrays must be 2D.")

    if y_train.ndim != 1 or y_eval.ndim != 1:
        raise ValueError("Label arrays must be 1D.")

    if len(X_train) != len(y_train):
        raise ValueError("Training features and labels have different lengths.")

    if len(X_eval) != len(y_eval):
        raise ValueError("Evaluation features and labels have different lengths.")

    if X_train.shape[1] != X_eval.shape[1]:
        raise ValueError("Training and evaluation feature counts must match.")

    if not np.isfinite(X_train).all() or not np.isfinite(X_eval).all():
        raise ValueError("Feature arrays must contain finite values.")

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training data must contain at least two classes.")

    if n_estimators <= 0:
        raise ValueError("n_estimators must be positive.")

    if k_features <= 0:
        raise ValueError("k_features must be positive.")

    results = {}

    # 1. Original Random Forest
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )

    results["random_forest"] = _evaluate_model(
        rf, X_train, y_train, X_eval, y_eval
    )

    # 2. Class-Weighted Random Forest
    weighted_rf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=random_state
    )

    results["class_weighted_random_forest"] = _evaluate_model(
        weighted_rf, X_train, y_train, X_eval, y_eval
    )

    # 3. Random Oversampling + Random Forest
    X_resampled, y_resampled = _random_oversample(
        X_train,
        y_train,
        random_state=random_state
    )

    oversampled_rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )

    results["random_oversampling_random_forest"] = _evaluate_model(
        oversampled_rf,
        X_resampled,
        y_resampled,
        X_eval,
        y_eval
    )

    # 4. Feature Selection + Random Forest
    selected_k = min(k_features, X_train.shape[1])

    selector = SelectKBest(
        score_func=f_classif,
        k=selected_k
    )

    X_train_selected = selector.fit_transform(X_train, y_train)
    X_eval_selected = selector.transform(X_eval)

    selected_rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )

    results["feature_selection_random_forest"] = _evaluate_model(
        selected_rf,
        X_train_selected,
        y_train,
        X_eval_selected,
        y_eval
    )

    return results
