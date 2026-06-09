import json
from pathlib import Path
import numpy as np
import streamlit as st

st.set_page_config(page_title="JOA Early Improvement Risk Prediction", page_icon="🧠", layout="wide")

@st.cache_data
def load_model_data():
    with open(Path(__file__).parent / "model_data_current.json", "r", encoding="utf-8") as f:
        return json.load(f)

MODEL = load_model_data()

def transform_input(values):
    arr = []
    for f in MODEL["numeric_features"]:
        v = values.get(f["name"], f["median"])
        try:
            v = float(v)
        except Exception:
            v = float(f["median"])
        arr.append((v - float(f["mean"])) / float(f["scale"]))
    for f in MODEL["categorical_features"]:
        val = str(values.get(f["name"], f["default"]))
        for cat in f["options"]:
            arr.append(1.0 if val == str(cat) else 0.0)
    return np.array(arr, dtype=float)

def knn_probability(x):
    X = np.array(MODEL["training_matrix"], dtype=float)
    y = np.array(MODEL["training_labels"], dtype=float)
    d = np.sqrt(np.sum((X - x.reshape(1, -1)) ** 2, axis=1))
    k = int(MODEL["n_neighbors"])
    idx = np.argsort(d)[:k]
    nd = d[idx]
    ny = y[idx]
    zero_mask = nd < 1e-12
    if np.any(zero_mask):
        p = float(np.mean(ny[zero_mask]))
    else:
        w = 1.0 / np.maximum(nd, 1e-12)
        p = float(np.sum(w * ny) / np.sum(w))
    return max(0.0, min(1.0, p))

def risk_label(p):
    if p < 0.25:
        return "Low risk", "normal"
    if p < 0.50:
        return "Intermediate risk", "off"
    return "High risk", "inverse"

st.title("JOA Early Improvement Risk Prediction Model")
st.caption("Outcome: early JOA improvement rate <50%. Final model: NeighborMethod / K-nearest neighbors.")

with st.sidebar:
    st.header("Model information")
    st.write(f"**Training cohort:** {MODEL['training_n']} patients")
    st.write(f"**Validation cohort:** {MODEL['validation_n']} patients")
    st.write(f"**Validation AUC:** {MODEL['validation_auc_ci']}")
    st.write("**Decision threshold:** 0.50")
    st.markdown("---")
    st.warning("This calculator is for academic research and clinical decision support. It should not replace physician judgment.")

values = {}
cat_tab, num_tab = st.tabs(["Categorical variables", "Numeric variables"])
with cat_tab:
    st.subheader("Categorical variables")
    cols = st.columns(3)
    for i, f in enumerate(MODEL["categorical_features"]):
        with cols[i % 3]:
            default_idx = f["options"].index(f["default"]) if f["default"] in f["options"] else 0
            values[f["name"]] = st.selectbox(f["name"].replace("_", " "), f["options"], index=default_idx, key=f"cat_{f['name']}")
with num_tab:
    st.subheader("Numeric variables")
    cols = st.columns(3)
    for i, f in enumerate(MODEL["numeric_features"]):
        with cols[i % 3]:
            help_text = None
            if f.get("min") is not None and f.get("max") is not None:
                help_text = f"Observed training range: {f['min']:.4g} to {f['max']:.4g}."
            values[f["name"]] = st.number_input(
                f["name"].replace("_", " "),
                value=float(f["default"]),
                step=0.1,
                format="%.6g",
                help=help_text,
                key=f"num_{f['name']}"
            )

st.markdown("---")
left, right = st.columns([1, 1])
with left:
    if st.button("Calculate risk", type="primary", use_container_width=True):
        x = transform_input(values)
        p = knn_probability(x)
        label, state = risk_label(p)
        st.session_state["risk_probability"] = p
        st.session_state["risk_label"] = label
        st.session_state["risk_state"] = state
with right:
    if st.button("Reset page", use_container_width=True):
        st.rerun()

if "risk_probability" in st.session_state:
    p = st.session_state["risk_probability"]
    label = st.session_state["risk_label"]
    state = st.session_state["risk_state"]
    st.metric("Predicted probability of early JOA improvement rate <50%", f"{p*100:.1f}%")
    st.progress(p)
    st.badge(label, color=state)
    if p >= 0.50:
        st.error("The patient is classified as high risk at the 0.50 decision threshold.")
    elif p >= 0.25:
        st.warning("The patient is in an intermediate-risk range. Consider individualized review and closer monitoring.")
    else:
        st.success("The patient is in a low-risk range under this model.")
else:
    st.info("Enter patient variables and click Calculate risk.")

st.markdown("### Interpretation")
st.write("The output is the estimated probability that the patient will have an early JOA improvement rate below 50%. The default classification threshold is 0.50, consistent with the model evaluation workflow.")
