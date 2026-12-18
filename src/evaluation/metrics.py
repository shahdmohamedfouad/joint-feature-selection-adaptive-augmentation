
import time
import numpy as np

from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    recall_score,
    average_precision_score,
    precision_recall_curve,
    auc
)


def calculate_g_mean(y_true, y_pred):
    """
    Calculate G-Mean for binary or multiclass classification.

    G-Mean = geometric mean of per-class recall values.
    """

    recalls = recall_score(
        y_true,
        y_pred,
        average=None,
        zero_division=0
    )

    # Avoid numerical issues when recall is zero.
    g_mean = np.prod(recalls) ** (1.0 / len(recalls))

    return float(g_mean)


def calculate_auc_pr(y_true, y_score):
    """
    Calculate Area Under the Precision-Recall Curve.

    Binary: uses Average Precision.
    Multiclass: uses macro Average Precision (one-vs-rest).
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    classes = np.unique(y_true)

    if len(classes) < 2:
        raise ValueError("AUC-PR requires at least two classes.")

    if y_score.ndim == 1:
        if len(classes) != 2:
            raise ValueError(
                "1D y_score is supported only for binary classification."
            )

        if not np.all(np.isfinite(y_score)):
            raise ValueError("y_score must contain finite values.")

        return float(average_precision_score(y_true, y_score))

    if y_score.ndim != 2:
        raise ValueError("y_score must be a 1D or 2D array.")

    if y_score.shape[0] != len(y_true):
        raise ValueError("y_score rows must match y_true length.")

    if y_score.shape[1] != len(classes):
        raise ValueError(
            "y_score columns must match the number of classes."
        )

    if not np.all(np.isfinite(y_score)):
        raise ValueError("y_score must contain finite values.")

    if len(classes) == 2:
        return float(
            average_precision_score(y_true, y_score[:, 1])
        )

    # Multiclass: one-vs-rest Average Precision per class.
    y_true_binary = np.column_stack([
        (y_true == cls).astype(int) for cls in classes
    ])

    return float(
        average_precision_score(
            y_true_binary,
            y_score,
            average="macro"
        )
    )


def calculate_metrics(
    y_true,
    y_pred,
    y_score=None,
    execution_time=None
):
    """
    Calculate classification evaluation metrics.

    Returns:
        Dictionary containing:
        - macro_f1
        - balanced_accuracy
        - g_mean
        - auc_pr
        - execution_time
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays.")

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must have equal non-zero lengths."
        )

    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("Labels must contain finite values.")

    if not np.all(np.isin(np.unique(y_pred), np.unique(y_true))):
        raise ValueError(
        "y_pred contains classes not present in y_true."
    )

    if execution_time is not None:
        if not np.isfinite(execution_time) or execution_time < 0:
            raise ValueError(
                "execution_time must be a non-negative finite number."
            )

    metrics = {
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "g_mean": calculate_g_mean(y_true, y_pred),

        "auc_pr": (
            calculate_auc_pr(y_true, y_score)
            if y_score is not None else None
        ),

        "execution_time": (
            float(execution_time)
            if execution_time is not None else None
        )
    }

    return metrics
