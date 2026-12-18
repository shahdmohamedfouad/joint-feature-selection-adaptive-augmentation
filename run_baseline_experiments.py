
from collections import defaultdict
from pathlib import Path
import csv
import json

import numpy as np

from src.utils.data_loader import load_processed
from src.evaluation.baselines import run_baselines


DATASETS = ["wdbc", "diabetes"]
SEEDS = [42, 43, 44]

RESULTS_DIR = Path("results/metrics")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Store individual seed results.
all_results = defaultdict(
    lambda: defaultdict(lambda: defaultdict(list))
)


for dataset_name in DATASETS:
    print(f"\n{'=' * 60}")
    print(f"Dataset: {dataset_name.upper()}")
    print(f"{'=' * 60}")

    for seed in SEEDS:
        print(f"\nRunning seed {seed}...")

        data = load_processed(dataset_name, seed=seed)

        n_features = data["X_train"].shape[1]
        k_features = max(1, int(np.ceil(n_features * 0.7)))

        print(
            f"Total features: {n_features} | "
            f"Selected features: {k_features}"
        )

        results = run_baselines(
            data,
            eval_split="val",
            random_state=seed,
            k_features=k_features
        )

        for model_name, metrics in results.items():
            for metric_name, value in metrics.items():
                all_results[dataset_name][model_name][metric_name].append(
                    float(value)
                )

            print(
                f"{model_name}: "
                f"Macro-F1 = {metrics['macro_f1']:.4f}"
            )


# Prepare detailed and summary records.
detailed_records = []
summary_records = []

for dataset_name in DATASETS:
    for model_name, metrics in all_results[dataset_name].items():

        metric_names = list(metrics.keys())

        # Save each seed result.
        for index, seed in enumerate(SEEDS):
            record = {
                "dataset": dataset_name,
                "model": model_name,
                "seed": seed
            }

            for metric_name in metric_names:
                record[metric_name] = metrics[metric_name][index]

            detailed_records.append(record)

        # Calculate mean and standard deviation.
        summary_record = {
            "dataset": dataset_name,
            "model": model_name,
            "num_seeds": len(SEEDS)
        }

        for metric_name, values in metrics.items():
            summary_record[f"{metric_name}_mean"] = float(
                np.mean(values)
            )
            summary_record[f"{metric_name}_std"] = float(
                np.std(values)
            )

        summary_records.append(summary_record)


# Save detailed results as CSV.
detailed_csv = RESULTS_DIR / "baseline_results.csv"

if detailed_records:
    with detailed_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(detailed_records[0].keys())
        )
        writer.writeheader()
        writer.writerows(detailed_records)


# Save summary results as JSON.
summary_json = RESULTS_DIR / "baseline_results.json"

with summary_json.open("w", encoding="utf-8") as file:
    json.dump(
        {
            "evaluation_split": "validation",
            "seeds": SEEDS,
            "datasets": DATASETS,
            "summary": summary_records,
            "individual_runs": detailed_records
        },
        file,
        indent=4
    )


# Print final summary.
print("\n")
print("=" * 80)
print("FINAL BASELINE RESULTS (MEAN +/- STD)")
print("=" * 80)

for record in summary_records:
    print(f"\nDataset: {record['dataset'].upper()}")
    print(f"Model: {record['model']}")

    for key, value in record.items():
        if key.endswith("_mean"):
            metric = key[:-5]
            std = record[f"{metric}_std"]

            print(f"  {metric}: {value:.4f} +/- {std:.4f}")


print("\nSaved results:")
print(detailed_csv)
print(summary_json)
print("\nAll baseline experiments completed successfully.")
