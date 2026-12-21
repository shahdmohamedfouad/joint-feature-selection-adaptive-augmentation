
import json
from pathlib import Path

import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "xai"
STABILITY = RESULTS / "stability"

st.set_page_config(
    page_title="Multi-Agent XAI Dashboard",
    page_icon="🧠",
    layout="wide",
)

st.title("Multi-Agent Reinforcement Learning — XAI Dashboard")
st.caption("SHAP | LIME | Counterfactuals | Stability Analysis")


def load_json(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    return None


folders = sorted(RESULTS.glob("xai_demo_*_seed*"))
runs = {}

for folder in folders:
    summary = load_json(folder / "summary.json")
    if summary:
        runs[folder.name] = summary

if not runs:
    st.error("No XAI experiment summaries found in results/xai.")
    st.stop()

# Sidebar
st.sidebar.header("Experiment Selection")
run_name = st.sidebar.selectbox("Select experiment", list(runs.keys()))
data = runs[run_name]

st.sidebar.write(f"Dataset: {data.get('dataset', run_name)}")
st.sidebar.write(f"Seed: {data.get('seed', 'Not recorded')}")

# Metrics
st.header("Experiment Overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Macro-F1", f"{data.get('final_macro_f1', 0):.4f}")
c2.metric("Selected Features", data.get("selected_features", 0))
c3.metric("Synthetic Samples", f"{data.get('synthetic_samples', 0):,}")
c4.metric("Steps", data.get("steps", 0))

# SHAP
st.divider()
st.header("1. SHAP Explanations")

shap = data.get("shap_comparison", {})

c1, c2 = st.columns(2)
c1.metric(
    "Before/After Spearman",
    f"{shap.get('spearman_rank_correlation', 0):.3f}"
)
c2.metric(
    "Top-5 Overlap",
    f"{shap.get('top_k_overlap', 0):.1%}"
)

before = shap.get("top_before", [])
after = shap.get("top_after", [])

c1, c2 = st.columns(2)
with c1:
    st.subheader("Top Features Before Augmentation")
    st.dataframe(pd.DataFrame({"Feature": before}), hide_index=True)

with c2:
    st.subheader("Top Features After Augmentation")
    st.dataframe(pd.DataFrame({"Feature": after}), hide_index=True)

gained = shap.get("gained_importance", [])
lost = shap.get("lost_importance", [])

c1, c2 = st.columns(2)
with c1:
    st.subheader("Gained Importance")
    if gained:
        st.dataframe(pd.DataFrame(gained), hide_index=True)
    else:
        st.info("No gained importance data.")

with c2:
    st.subheader("Lost Importance")
    if lost:
        st.dataframe(pd.DataFrame(lost), hide_index=True)
    else:
        st.info("No lost importance data.")

image_path = RESULTS / run_name / "shap_before_after.png"
if image_path.exists():
    st.image(str(image_path), caption="SHAP Before vs After Augmentation")

# LIME
st.divider()
st.header("2. LIME Explanations")

lime = data.get("lime_misclassified", [])

if lime:
    for i, item in enumerate(lime):
        with st.expander(
            f"Misclassified Example {i + 1} — Row {item.get('validation_row')}"
        ):
            c1, c2, c3 = st.columns(3)
            c1.metric("True Class", str(item.get("true_class")))
            c2.metric("Predicted Class", str(item.get("predicted_class")))
            c3.metric("Local Model R²", f"{item.get('local_model_r2', 0):.3f}")

            weights = item.get("weights", [])
            if weights:
                st.dataframe(pd.DataFrame(weights), hide_index=True)
else:
    st.info("No LIME examples available.")

lime_image = RESULTS / run_name / "lime_example.png"
if lime_image.exists():
    st.image(str(lime_image), caption="LIME Explanation")

# Decision Log
st.divider()
st.header("3. Agent Decisions")

decision_path = data.get("decision_log")
if decision_path:
    log_file = ROOT / decision_path
    if log_file.exists():
        records = []
        for line in log_file.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

        if records:
            st.dataframe(pd.json_normalize(records), use_container_width=True)
        else:
            st.info("Decision log is empty.")
    else:
        st.warning(f"Decision log not found: {decision_path}")
else:
    st.info("No decision log path recorded.")

# Counterfactual
st.divider()
st.header("4. Counterfactual Explanation")

st.write(
    "The counterfactual module identifies the closest valid alternative "
    "action under the current action mask."
)
st.info(
    "This is an action-space alternative, not a verified DQN/PPO policy flip."
)
st.code(
    "explain_feature_counterfactual(agent, original_action, action_mask)\n"
    "explain_augmentation_counterfactual(agent, original_action, action_mask)",
    language="python",
)

# Stability
st.divider()
st.header("5. Stability Across Seeds")

stability_file = STABILITY / "stability_summary.json"
stability = load_json(stability_file)

if stability:
    rows = []
    for dataset, values in stability.items():
        rows.append({
            "Dataset": dataset,
            "Seeds": ", ".join(map(str, values["seeds"])),
            "Mean Macro-F1": values["mean_macro_f1"],
            "Std Macro-F1": values["std_macro_f1"],
            "Mean SHAP Spearman": values["mean_within_run_shap_spearman"],
            "Top-5 Overlap Before": values["mean_pairwise_top5_overlap_before"],
            "Top-5 Overlap After": values["mean_pairwise_top5_overlap_after"],
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    pairwise_file = STABILITY / "pairwise_stability.csv"
    if pairwise_file.exists():
        st.subheader("Pairwise Seed Comparison")
        st.dataframe(
            pd.read_csv(pairwise_file),
            use_container_width=True,
        )
else:
    st.warning("Stability results not found. Run the stability evaluator first.")

st.divider()
st.caption("XAI Dashboard — Project Phase 3")
