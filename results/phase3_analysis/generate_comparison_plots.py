import os
import pandas as pd
import matplotlib.pyplot as plt

base = "results/phase3_analysis"
source = "results/phase3_dqn_qmix/summary_table.csv"
out = os.path.join(base, "plots")
os.makedirs(out, exist_ok=True)

df = pd.read_csv(source)
df["method"] = df["method"].astype(str)

metrics = {
    "macro_f1": "Macro-F1",
    "balanced_accuracy": "Balanced Accuracy",
    "g_mean": "G-Mean",
    "auc_pr": "AUC-PR"
}

for metric, label in metrics.items():
    mean_col = metric + "_mean"
    std_col = metric + "_std"

    if mean_col not in df.columns:
        print(f"Skipped {label}: column not found")
        continue

    pivot = df.pivot(index="dataset", columns="method", values=mean_col)
    ax = pivot.plot(kind="bar", figsize=(12, 6), width=0.8)

    if std_col in df.columns:
        errors = df.pivot(index="dataset", columns="method", values=std_col)
        for i, method in enumerate(pivot.columns):
            ax.errorbar(
                [x + (i - (len(pivot.columns)-1)/2) * (0.8/len(pivot.columns))
                 for x in range(len(pivot.index))],
                pivot[method].values,
                yerr=errors[method].values,
                fmt="none", capsize=3, color="black", alpha=0.6
            )

    ax.set_title(f"{label} Comparison Across Datasets")
    ax.set_xlabel("Dataset")
    ax.set_ylabel(label)
    ax.legend(title="Algorithm", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"{metric}_comparison.png"), dpi=200)
    plt.close()

# PPO vs MAPPO: available existing runs only
ppo_file = os.path.join(base, "ppo_mappo_summary.csv")
if os.path.exists(ppo_file):
    ppo = pd.read_csv(ppo_file)
    ppo = ppo[ppo["Algorithm"].str.lower().isin(["ppo", "mappo"])].copy()
    ppo["label"] = ppo["Algorithm"].str.upper()
    pivot = ppo.pivot(index="Dataset", columns="label", values="Macro_F1_Mean")
    ax = pivot.plot(kind="bar", figsize=(8, 5), width=0.7)
    ax.set_title("PPO vs MAPPO – Available Results")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Macro-F1 Mean")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "ppo_mappo_comparison.png"), dpi=200)
    plt.close()

# XAI ablation: compare full and No-XAI methods
ablation = df[df["method"].str.contains("No-XAI|No XAI", case=False, na=False)].copy()
if not ablation.empty:
    selected = df[df["method"].str.contains("DQN Tuned|QMIX", case=False, na=False)].copy()
    selected = pd.concat([selected, ablation]).drop_duplicates()
    pivot = selected.pivot(index="dataset", columns="method", values="macro_f1_mean")
    ax = pivot.plot(kind="bar", figsize=(12, 6), width=0.8)
    ax.set_title("XAI vs No-XAI Ablation – Macro-F1")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Macro-F1 Mean")
    ax.legend(title="Experiment", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "xai_ablation_comparison.png"), dpi=200)
    plt.close()

print("Charts saved in:", out)
for f in sorted(os.listdir(out)):
    print(f)
