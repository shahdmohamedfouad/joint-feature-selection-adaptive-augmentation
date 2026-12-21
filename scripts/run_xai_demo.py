
"""XAI demonstration (Member 6).

Runs an episode of the agents and explains their decisions using SHAP/LIME.

For Credit Card Fraud, a smaller stratified demo sample is used:
- All minority-class (Fraud) rows are retained.
- A reproducible sample of majority-class (Normal) rows is selected.

The original processed datasets are never modified.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.agents import AgentTeam
from src.agents.policies import RandomMaskedLearner
from src.environment.joint_environment import FeatureAugmentationEnv
from src.utils.data_loader import load_processed
from src.xai import DecisionLogger, compare_shap, explain_misclassified, shap_fn


def stratified_demo_sample(X, y, majority_limit, seed):
    """Keep every minority-class row and sample the majority class."""
    X = np.asarray(X)
    y = np.asarray(y)

    classes, counts = np.unique(y, return_counts=True)

    if len(classes) != 2:
        raise ValueError(
            "Credit Card demo sampling expects binary classification."
        )

    minority_class = classes[np.argmin(counts)]
    majority_class = classes[np.argmax(counts)]

    rng = np.random.default_rng(seed)

    minority_indices = np.flatnonzero(y == minority_class)
    majority_indices = np.flatnonzero(y == majority_class)

    selected_majority = rng.choice(
        majority_indices,
        size=min(majority_limit, len(majority_indices)),
        replace=False
    )

    indices = np.concatenate([
        minority_indices,
        selected_majority
    ])

    rng.shuffle(indices)

    return X[indices], y[indices]


def full_shap(env):
    """Fresh SHAP matrix for the current classifier (no cache)."""
    ref = env.X_train_original[
        env.xai_provider.reference_index
    ][:, env.feature_mask]

    return shap_fn(
        env.model,
        ref,
        env.feature_mask,
        env.classes
    )


def run_episode(env, team, logger, seed, max_steps):
    states, info = env.reset(seed=seed)

    shap_start = full_shap(env)
    weak_start = env.last_weak_region_scores.copy()

    records = []

    for _ in range(max_steps):
        shap_b = env.last_shap_scores.copy()
        weak_b = env.last_weak_region_scores.copy()
        mask_b = env.feature_mask.copy()
        f1_b = env.per_class_f1.copy()

        actions = team.select_actions(
            states,
            info["action_masks"]
        )

        t0 = time.perf_counter()

        next_states, reward, term, trunc, next_info = env.step(actions)

        desc = team.describe_actions(
            actions,
            feature_mask_before=mask_b,
            effective_amount=next_info["effective_amount"]
        )

        records.append(
            logger.log_step(
                0,
                env,
                actions,
                next_info,
                shap_before=shap_b,
                weak_before=weak_b,
                mask_before=mask_b,
                class_f1_before=f1_b,
                descriptions=desc,
                step_time=time.perf_counter() - t0
            )
        )

        team.observe(
            states,
            info["action_masks"],
            actions,
            reward,
            next_states,
            next_info["action_masks"],
            term,
            trunc
        )

        states, info = next_states, next_info

        if term or trunc:
            break

    team.end_episode()

    return shap_start, weak_start, records


def plot_shap(before, after, names, path, top=12):
    gb, ga = before.sum(1), after.sum(1)

    idx = np.argsort(-(gb + ga))[:top][::-1]
    y = np.arange(len(idx))

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.barh(y - 0.2, gb[idx], 0.4,
            label="Before (episode start)", color="#4C78A8")

    ax.barh(y + 0.2, ga[idx], 0.4,
            label="After (episode end)", color="#F58518")

    ax.set_yticks(y, [names[i] for i in idx])
    ax.set_xlabel("Mean |SHAP| (summed over classes)")
    ax.set_title("SHAP feature importance before vs after the agents' decisions")
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_weak(records, start, classes, path):
    series = [start] + [
        r["xai_before"]["weak_region"] for r in records[1:]
    ]

    arr = np.asarray(series, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4))

    for c, label in enumerate(classes):
        ax.plot(arr[:, c], marker="o", label=f"class {label}")

    ax.set_xlabel("Step")
    ax.set_ylabel("Weak-region score")
    ax.set_ylim(0, max(0.05, arr.max() * 1.2))
    ax.set_title("Weak-region score per class during the episode")
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_lime(example, path):
    w = example["weights"][::-1]

    fig, ax = plt.subplots(figsize=(8, 4))

    vals = [x["weight"] for x in w]

    ax.barh(
        range(len(w)),
        vals,
        color=[
            "#54A24B" if v > 0 else "#E45756"
            for v in vals
        ]
    )

    ax.axvline(0, color="black", linewidth=1)

    ax.set_yticks(
        range(len(w)),
        [x["rule"] for x in w]
    )

    ax.set_xlabel(
        f"LIME weight toward true class {example['true_class']} "
        "(green: toward true class, red: away from it)"
    )

    ax.set_title(
        f"LIME: validation row {example['validation_row']} "
        f"(true {example['true_class']}, predicted {example['predicted_class']})"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=12)

    ap.add_argument(
        "--light",
        action="store_true",
        help="Light mode (faster)"
    )

    ap.add_argument(
        "--dataset",
        default="wdbc",
        help="Dataset: wdbc, diabetes, dry_bean, creditcard"
    )

    args = ap.parse_args()

    data = load_processed(
        args.dataset,
        seed=args.seed
    )

    names = [str(n) for n in data["feature_names"]]

    X_tr = data["X_train"]
    y_tr = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    # Credit Card: use a smaller demo sample only.
    # All Fraud rows are retained in both splits.
    if args.dataset == "creditcard":

        print("\nCredit Card Demo Sampling")

        print(
            f"Original train: {len(y_tr):,} rows | "
            f"classes: {dict(zip(*np.unique(y_tr, return_counts=True)))}"
        )

        print(
            f"Original validation: {len(y_val):,} rows | "
            f"classes: {dict(zip(*np.unique(y_val, return_counts=True)))}"
        )

        X_tr, y_tr = stratified_demo_sample(
            X_tr,
            y_tr,
            majority_limit=20000,
            seed=args.seed
        )

        X_val, y_val = stratified_demo_sample(
            X_val,
            y_val,
            majority_limit=5000,
            seed=args.seed + 1
        )

        print(
            f"Sampled train: {len(y_tr):,} rows | "
            f"classes: {dict(zip(*np.unique(y_tr, return_counts=True)))}"
        )

        print(
            f"Sampled validation: {len(y_val):,} rows | "
            f"classes: {dict(zip(*np.unique(y_val, return_counts=True)))}"
        )

    env = FeatureAugmentationEnv(
        X_tr,
        y_tr,
        X_val,
        y_val,
        light_mode=args.light
    )

    env.max_steps = max(env.max_steps, args.steps)

    team = AgentTeam.from_env(
        env,
        RandomMaskedLearner(seed=args.seed),
        RandomMaskedLearner(seed=args.seed + 1)
    )

    run_id = f"xai_demo_{args.dataset}_seed{args.seed}"

    logger = DecisionLogger(
        log_dir="logs",
        run_id=run_id,
        dataset=args.dataset,
        algorithm="random_masked",
        seed=args.seed,
        mode="light" if args.light else "full",
        feature_names=names
    )

    out_dir = os.path.join("results", "xai", run_id)
    os.makedirs(out_dir, exist_ok=True)

    shap_before, weak_start, records = run_episode(
        env,
        team,
        logger,
        args.seed,
        args.steps
    )

    shap_after = full_shap(env)

    comparison = compare_shap(
        shap_before,
        shap_after,
        names
    )

    lime = explain_misclassified(
        env,
        feature_names=names,
        max_rows=3
    )

    plot_shap(
        shap_before,
        shap_after,
        names,
        os.path.join(out_dir, "shap_before_after.png")
    )

    plot_weak(
        records,
        weak_start,
        env.classes,
        os.path.join(out_dir, "weak_region.png")
    )

    if lime:
        plot_lime(
            lime[0],
            os.path.join(out_dir, "lime_example.png")
        )

    summary = {
        "run_id": run_id,
        "dataset": args.dataset,
        "seed": args.seed,
        "mode": "light" if args.light else "full",
        "steps": len(records),
        "final_macro_f1": float(env.current_f1),
        "selected_features": int(env.feature_mask.sum()),
        "synthetic_samples": int(env.total_synthetic_samples),
        "shap_cache": {
            "computations": env.xai_provider.cache.n_computations,
            "hits": env.xai_provider.cache.n_hits
        },
        "shap_comparison": comparison,
        "lime_misclassified": lime,
        "decision_log": logger.path
    }

    with open(
        os.path.join(out_dir, "summary.json"),
        "w",
        encoding="utf-8"
    ) as fh:
        json.dump(summary, fh, indent=2)

    print(
        f"\nRun {run_id}: {len(records)} steps, "
        f"final Macro-F1 {env.current_f1:.4f}, "
        f"{int(env.feature_mask.sum())} features, "
        f"{env.total_synthetic_samples} synthetic rows"
    )

    print("\nDecision explanations:")

    for r in records:
        print(f"  step {r['step']:>2}  reward {r['reward']:+.4f}")
        print(f"     - {r['explanation']['feature_agent']['text']}")
        print(f"     - {r['explanation']['augmentation_agent']['text']}")

    print(
        f"\nSHAP rank correlation before/after: "
        f"{comparison['spearman_rank_correlation']:.3f}"
    )

    print(f"Top features before: {comparison['top_before']}")
    print(f"Top features after:  {comparison['top_after']}")

    if lime:
        e = lime[0]

        print(
            f"\nLIME, validation row {e['validation_row']} "
            f"(true {e['true_class']}, predicted {e['predicted_class']}):"
        )

        for w in e["weights"]:
            print(f"     {w['weight']:+.3f}  {w['rule']}")

    print(f"\nSaved: {logger.path} and {out_dir}/")


if __name__ == "__main__":
    main()
