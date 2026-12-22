import csv
import math
from pathlib import Path
from collections import defaultdict
import statistics
import matplotlib.pyplot as plt

ROOT = Path("results")
OUT = ROOT / "phase2_comparison"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "DQN": ROOT / "dqn" / "final_results.csv",
    "PPO": ROOT / "ppo_10" / "final_results.csv",
}

METRICS = {
    "Macro-F1": ("test_macro_f1", "baseline_test_macro_f1"),
    "Balanced Accuracy": ("test_balanced_accuracy", "baseline_test_balanced_accuracy"),
    "G-Mean": ("test_g_mean", "baseline_test_g_mean"),
    "AUC-PR": ("test_auc_pr", "baseline_test_auc_pr"),
}

def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

data = {}
for algorithm, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    data[algorithm] = read_csv(path)

records = {}
for algorithm, rows in data.items():
    for row in rows:
        key = (row["dataset"], int(row["seed"]))
        if key not in records:
            records[key] = {}
        records[key][algorithm] = row

output_rows = []

for (dataset, seed), algorithms in sorted(records.items()):
    if "DQN" not in algorithms or "PPO" not in algorithms:
        print(f"WARNING: Missing DQN or PPO for {dataset}, seed {seed}")
        continue

    dqn = algorithms["DQN"]
    ppo = algorithms["PPO"]

    baseline = {}
    for label, (_, baseline_col) in METRICS.items():
        dqn_value = float(dqn[baseline_col])
        ppo_value = float(ppo[baseline_col])
        if not math.isclose(dqn_value, ppo_value, rel_tol=1e-5, abs_tol=1e-5):
            print(f"WARNING: Baseline mismatch: {dataset}, seed {seed}, {label}")
        baseline[label] = (dqn_value + ppo_value) / 2

    for model in ("Baseline", "DQN", "PPO"):
        row = {"dataset": dataset, "seed": seed, "model": model}
        for label, (test_col, _) in METRICS.items():
            if model == "Baseline":
                row[label] = baseline[label]
            else:
                row[label] = float(algorithms[model][test_col])
        if model != "Baseline":
            row["training_time_s"] = float(algorithms[model]["train_time_s"])
            row["selected_features"] = int(algorithms[model]["selected_features"])
            row["synthetic_samples"] = int(algorithms[model]["synthetic_samples"])
        else:
            row["training_time_s"] = ""
            row["selected_features"] = ""
            row["synthetic_samples"] = ""
        output_rows.append(row)

if not output_rows:
    raise RuntimeError("No matching DQN/PPO seed pairs found.")

columns = [
    "dataset", "seed", "model", *METRICS.keys(),
    "training_time_s", "selected_features", "synthetic_samples"
]

with (OUT / "comparison_by_seed.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(output_rows)

summary = []
for dataset in sorted(set(r["dataset"] for r in output_rows)):
    for model in ("Baseline", "DQN", "PPO"):
        subset = [r for r in output_rows if r["dataset"] == dataset and r["model"] == model]
        row = {"dataset": dataset, "model": model, "n_seeds": len(subset)}
        for metric in METRICS:
            values = [r[metric] for r in subset]
            row[metric + "_mean"] = statistics.mean(values)
            row[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        if model != "Baseline":
            times = [r["training_time_s"] for r in subset]
            row["training_time_mean_s"] = statistics.mean(times)
        else:
            row["training_time_mean_s"] = ""
        summary.append(row)

summary_columns = list(summary[0].keys())
with (OUT / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=summary_columns)
    writer.writeheader()
    writer.writerows(summary)

# Create one metric comparison chart per dataset.
for dataset in sorted(set(r["dataset"] for r in output_rows)):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for ax, metric in zip(axes, METRICS):
        models = ("Baseline", "DQN", "PPO")
        means, errors = [], []
        for model in models:
            item = next(s for s in summary if s["dataset"] == dataset and s["model"] == model)
            means.append(item[metric + "_mean"])
            errors.append(item[metric + "_std"])

        ax.bar(models, means, yerr=errors, capsize=5)
        ax.set_title(metric)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"{dataset.upper()} - Baseline vs DQN vs PPO")
    fig.tight_layout()
    fig.savefig(OUT / f"{dataset}_metrics_comparison.png", dpi=200)
    plt.close(fig)

# Training time comparison (DQN vs PPO).
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, dataset in zip(axes, sorted(set(r["dataset"] for r in output_rows))):
    models = ("DQN", "PPO")
    means = [
        next(s for s in summary if s["dataset"] == dataset and s["model"] == model)["training_time_mean_s"]
        for model in models
    ]
    ax.bar(models, means)
    ax.set_title(dataset.upper())
    ax.set_ylabel("Mean training time (seconds)")
    ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "training_time_comparison.png", dpi=200)
plt.close(fig)

# Human-readable report.
lines = [
    "# Phase 2 - DQN and PPO Evaluation",
    "",
    "Comparison uses the three shared seeds (42, 43, 44).",
    "Baseline metrics are taken from the per-run no-augmentation baseline",
    "reported alongside DQN/PPO, ensuring the same held-out test split.",
    "Values are mean +/- sample standard deviation across seeds.",
    "",
]

for dataset in sorted(set(r["dataset"] for r in output_rows)):
    lines += [f"## {dataset.upper()}", "", "| Model | " +
              " | ".join(METRICS.keys()) + " |", "|---|" +
              "|---:|" * len(METRICS)]
    for model in ("Baseline", "DQN", "PPO"):
        item = next(s for s in summary if s["dataset"] == dataset and s["model"] == model)
        vals = [
            f'{item[m + "_mean"]:.4f} +/- {item[m + "_std"]:.4f}'
            for m in METRICS
        ]
        lines.append("| " + model + " | " + " | ".join(vals) + " |")

    lines += ["", "| Algorithm | Mean training time (seconds) |", "|---|---:|"]
    for model in ("DQN", "PPO"):
        item = next(s for s in summary if s["dataset"] == dataset and s["model"] == model)
        lines.append(f'| {model} | {item["training_time_mean_s"]:.2f} |')
    lines.append("")

lines += [
    "## Interpretation",
    "",
    "Results should be interpreted per dataset. A higher score is better for all",
    "four predictive metrics. Training time is reported separately and is not",
    "a measure of predictive quality. With three seeds, conclusions should be",
    "treated as descriptive rather than definitive statistical evidence.",
    "",
]

(OUT / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")

print("\nPhase 2 comparison generated successfully.")
print(f"Output folder: {OUT.resolve()}")
for path in sorted(OUT.iterdir()):
    print(path.name)
print("\nSummary:")
for row in summary:
    print(row["dataset"], row["model"],
          "Macro-F1:", f'{row["Macro-F1_mean"]:.4f} +/- {row["Macro-F1_std"]:.4f}')
