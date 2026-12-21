
import json
import csv
from pathlib import Path
from itertools import combinations
from statistics import mean, pstdev

ROOT = Path("results/xai")
OUTPUT = Path("results/xai/stability")
OUTPUT.mkdir(parents=True, exist_ok=True)

runs = []

for folder in sorted(ROOT.glob("xai_demo_*_seed*")):
    summary_file = folder / "summary.json"

    if not summary_file.exists():
        continue

    data = json.loads(summary_file.read_text(encoding="utf-8"))

    parts = folder.name.replace("xai_demo_", "").rsplit("_seed", 1)
    dataset = data.get("dataset") or parts[0]
    seed = data.get("seed") or int(parts[1])

    comparison = data["shap_comparison"]

    runs.append({
        "dataset": dataset,
        "seed": int(seed),
        "f1": data["final_macro_f1"],
        "within_run_spearman": comparison["spearman_rank_correlation"],
        "top_before": set(comparison["top_before"]),
        "top_after": set(comparison["top_after"]),
    })


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 1.0


pairwise = []

for dataset in sorted({r["dataset"] for r in runs}):
    selected = [r for r in runs if r["dataset"] == dataset]

    for a, b in combinations(selected, 2):
        pairwise.append({
            "dataset": dataset,
            "seed_a": a["seed"],
            "seed_b": b["seed"],
            "before_top5_overlap": jaccard(a["top_before"], b["top_before"]),
            "after_top5_overlap": jaccard(a["top_after"], b["top_after"]),
        })


with open(OUTPUT / "pairwise_stability.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "dataset", "seed_a", "seed_b",
        "before_top5_overlap", "after_top5_overlap"
    ])
    writer.writeheader()
    writer.writerows(pairwise)


summary = {}

for dataset in sorted({r["dataset"] for r in runs}):
    selected = [r for r in runs if r["dataset"] == dataset]
    comparisons = [p for p in pairwise if p["dataset"] == dataset]

    before = [p["before_top5_overlap"] for p in comparisons]
    after = [p["after_top5_overlap"] for p in comparisons]
    f1 = [r["f1"] for r in selected]
    correlations = [r["within_run_spearman"] for r in selected]

    summary[dataset] = {
        "seeds": [r["seed"] for r in selected],
        "mean_macro_f1": mean(f1),
        "std_macro_f1": pstdev(f1),
        "mean_within_run_shap_spearman": mean(correlations),
        "mean_pairwise_top5_overlap_before": mean(before) if before else None,
        "mean_pairwise_top5_overlap_after": mean(after) if after else None,
        "number_of_seed_pairs": len(comparisons),
    }

(OUTPUT / "stability_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print(json.dumps(summary, indent=2))
print(f"\nSaved results to: {OUTPUT}")
