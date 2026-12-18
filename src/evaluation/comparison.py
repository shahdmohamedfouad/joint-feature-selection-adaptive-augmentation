
import math
from collections.abc import Mapping


def compare_results(
    baseline_results,
    rl_results=None,
    sort_by="macro_f1"
):
    """
    Combine baseline and RL results into one comparison table.

    Expected input:
        {
            "model_name": {
                "macro_f1": 0.95,
                "balanced_accuracy": 0.94,
                ...
            }
        }

    Returns:
        A list of dictionaries sorted by the selected metric.
    """

    if not isinstance(baseline_results, Mapping):
        raise TypeError("baseline_results must be a dictionary.")

    if rl_results is not None and not isinstance(rl_results, Mapping):
        raise TypeError("rl_results must be a dictionary or None.")

    combined_results = {}

    for results_group in (baseline_results, rl_results or {}):
        for model_name, metrics in results_group.items():

            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError("Model names must be non-empty strings.")

            if model_name in combined_results:
                raise ValueError(f"Duplicate model name: {model_name}")

            if not isinstance(metrics, Mapping) or not metrics:
                raise ValueError(
                    f"Metrics for {model_name} must be a non-empty dictionary."
                )

            validated_metrics = {}

            for metric_name, value in metrics.items():
                if value is None:
                    validated_metrics[metric_name] = None
                    continue

                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(
                        f"{metric_name} for {model_name} must be numeric."
                    )

                if not math.isfinite(value):
                    raise ValueError(
                        f"{metric_name} for {model_name} must be finite."
                    )

                validated_metrics[metric_name] = value

            combined_results[model_name] = validated_metrics

    if not combined_results:
        raise ValueError("No results were provided.")

    if not any(sort_by in metrics for metrics in combined_results.values()):
        raise ValueError(f"Metric '{sort_by}' was not found.")

    comparison_table = []

    for model_name, metrics in combined_results.items():
        row = {"model": model_name}
        row.update(metrics)
        comparison_table.append(row)

    # Higher scores are better; lower execution time is better.
    reverse = sort_by != "execution_time"

    comparison_table.sort(
        key=lambda row: (
            row.get(sort_by) is None,
            -(row[sort_by] or 0) if reverse else (row[sort_by] or 0)
        )
    )

    return comparison_table
