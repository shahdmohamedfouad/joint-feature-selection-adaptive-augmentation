import os
import csv
import json
import runpy

from src.agents.team import AgentTeam
from src.algorithms.dqn import DQNLearner
from src.algorithms.ppo import PPOLearner

demo = runpy.run_path("scripts/run_xai_demo.py")
data = demo["load_processed"]("wdbc", seed=42)
Env = demo["FeatureAugmentationEnv"]
names = [str(n) for n in data["feature_names"]]

dqn_dir = "results/dqn_tuned/checkpoints/dqn_wdbc_seed42"
ppo_dir = "results/ppo_10/checkpoints/ppo_wdbc_seed42"


def build_team(env, algorithm):
    if algorithm == "dqn":
        feature = DQNLearner.load(os.path.join(dqn_dir, "feature_agent"))
        augmentation = DQNLearner.load(os.path.join(dqn_dir, "augmentation_agent"))
    else:
        feature = PPOLearner.load(os.path.join(ppo_dir, "feature_agent"))
        augmentation = PPOLearner.load(os.path.join(ppo_dir, "augmentation_agent"))

    return AgentTeam.from_env(env, feature, augmentation, feature_names=names)


rows = []

for trajectory in ("dqn", "ppo"):
    env = Env(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    driver = build_team(env, trajectory)
    other = build_team(env, "ppo" if trajectory == "dqn" else "dqn")

    states, info = env.reset(seed=42)

    for step in range(12):
        masks = info["action_masks"]

        driver_actions = driver.select_actions(states, masks, explore=False)
        other_actions = other.select_actions(states, masks, explore=False)

        if trajectory == "dqn":
            da, pa = driver_actions, other_actions
        else:
            pa, da = driver_actions, other_actions

        rows.append({
            "trajectory": trajectory,
            "step": step + 1,
            "dqn_feature": da["feature_agent"],
            "ppo_feature": pa["feature_agent"],
            "feature_agreement": da["feature_agent"] == pa["feature_agent"],
            "dqn_augmentation": da["augmentation_agent"],
            "ppo_augmentation": pa["augmentation_agent"],
            "augmentation_agreement": da["augmentation_agent"] == pa["augmentation_agent"]
        })

        states, _, terminated, truncated, info = env.step(driver_actions)
        if terminated or truncated:
            break

    env.close()

os.makedirs("results/xai", exist_ok=True)

csv_path = "results/xai/dqn_ppo_comparison_wdbc_seed42.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "dataset": "wdbc",
    "seed": 42,
    "total_compared_states": len(rows),
    "trajectories": {}
}

for trajectory in ("dqn", "ppo"):
    subset = [r for r in rows if r["trajectory"] == trajectory]
    n = len(subset)

    summary["trajectories"][trajectory] = {
        "states": n,
        "feature_agreement": sum(r["feature_agreement"] for r in subset),
        "feature_agreement_rate": sum(r["feature_agreement"] for r in subset) / n,
        "augmentation_agreement": sum(r["augmentation_agreement"] for r in subset),
        "augmentation_agreement_rate": sum(r["augmentation_agreement"] for r in subset) / n
    }

json_path = "results/xai/dqn_ppo_comparison_summary.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("Saved:", csv_path)
print("Saved:", json_path)
print(json.dumps(summary, indent=4))
