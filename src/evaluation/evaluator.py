
import time
import numpy as np

from src.evaluation.metrics import calculate_metrics


def evaluate_predictions(
    y_true,
    y_pred,
    y_score=None,
    execution_time=None
):
    """
    Evaluate already generated predictions.

    This function does not train or run a model.
    It reuses the shared metrics implementation.
    """

    return calculate_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_score=y_score,
        execution_time=execution_time
    )


def evaluate_model(model, X, y_true):
    """
    Evaluate an already-trained classification model.

    Measures inference time (predict + score prediction),
    excluding model training and metric calculation.

    Returns:
        Dictionary containing:
        macro_f1, balanced_accuracy, g_mean,
        auc_pr, execution_time.
    """

    if not hasattr(model, "predict") or not callable(model.predict):
        raise TypeError("model must provide a callable predict method.")

    y_true = np.asarray(y_true)

    if y_true.ndim != 1 or len(y_true) == 0:
        raise ValueError("y_true must be a non-empty 1D array.")

    if not hasattr(X, "__len__") or len(X) != len(y_true):
        raise ValueError("X and y_true must have equal sample counts.")

    start_time = time.perf_counter()

    y_pred = model.predict(X)

    y_score = None

    if hasattr(model, "predict_proba") and callable(model.predict_proba):
        y_score = model.predict_proba(X)

    elif hasattr(model, "decision_function") and callable(
        model.decision_function
    ):
        y_score = model.decision_function(X)

    execution_time = time.perf_counter() - start_time

    return evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_score=y_score,
        execution_time=execution_time
    )


def calculate_average_cumulative_reward(episode_returns):
    """
    Calculate the average cumulative reward across episodes.

    episode_returns must contain one total reward per episode,
    not individual timestep rewards.
    """

    episode_returns = np.asarray(episode_returns, dtype=float)

    if episode_returns.ndim != 1 or len(episode_returns) == 0:
        raise ValueError(
            "episode_returns must be a non-empty 1D array."
        )

    if not np.all(np.isfinite(episode_returns)):
        raise ValueError("episode_returns must contain finite values.")

    return float(np.mean(episode_returns))
