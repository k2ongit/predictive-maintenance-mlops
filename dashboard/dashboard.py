import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import streamlit as st
import pandas as pd
import json
import plotly.express as px

from monitoring.live_model_monitor import compute_live_metrics
from src.drift import detect_drift
from src.data_processing import load_and_preprocess
from streamlit_autorefresh import st_autorefresh

# ------------------------------------------------
# Page Configuration (must be first Streamlit call)
# ------------------------------------------------
st.set_page_config(
    page_title="Predictive Maintenance AI Monitoring",
    layout="wide"
)

# ------------------------------------------------
# Dashboard Theme Styling
# ------------------------------------------------
st.markdown("""
<style>

/* Background */
.stApp {
    background-color: #0f172a;
    color: #e5e7eb;
}

/* Titles */
h1 {color: #22c55e;}
h2 {color: #38bdf8;}
h3 {color: #facc15;}

/* Metric cards */
div[data-testid="metric-container"] {
   background-color: #1e293b;
   border: 1px solid #334155;
   padding: 15px;
   border-radius: 10px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #020617;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background-color: #1e293b;
}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# Paths
# ------------------------------------------------
LOG_FILE = os.path.join(BASE_DIR, "data", "prediction_logs.csv")
REGISTRY_FILE = os.path.join(BASE_DIR, "models", "model_registry.json")
DATA_FILE = os.path.join(BASE_DIR, "data", "ai4i.csv")

# ------------------------------------------------
# Dashboard Title
# ------------------------------------------------
st.title("⚙ Predictive Maintenance ML Monitoring Dashboard")

st.sidebar.title("⚙ System Monitoring")
st.sidebar.info("Real-time monitoring for Predictive Maintenance ML system")

# Auto refresh every 10 seconds
st_autorefresh(interval=10000, key="dashboard_refresh")

# ------------------------------------------------
# Load Model Registry
# ------------------------------------------------
with open(REGISTRY_FILE) as f:
    registry = json.load(f)

current_model = registry.get("production_model", "Unknown")

# ------------------------------------------------
# Load Prediction Logs
# ------------------------------------------------
if os.path.exists(LOG_FILE):
    df = pd.read_csv(LOG_FILE)
else:
    df = pd.DataFrame()

# ------------------------------------------------
# System Overview KPIs
# ------------------------------------------------
st.header("📊 System Overview")

col1, col2, col3, col4 = st.columns(4)

total_predictions = len(df)
failure_predictions = 0
failure_rate = 0

if not df.empty:
    failure_predictions = df["predicted_label"].sum()
    failure_rate = failure_predictions / total_predictions if total_predictions else 0

col1.metric("Total Predictions", total_predictions)
col2.metric("Failure Predictions", failure_predictions)
col3.metric("Failure Rate", f"{failure_rate:.2%}")
col4.metric("Production Model", current_model)

st.divider()

# ------------------------------------------------
# Model Performance Metrics
# ------------------------------------------------
st.header("📈 Model Performance Metrics")

metrics = compute_live_metrics()

col1, col2 = st.columns(2)

if metrics:
    col1.metric("Live ROC-AUC", metrics["roc_auc"])
    col2.metric("Live F1 Score", metrics["f1_score"])
else:
    col1.metric("Live ROC-AUC", "N/A")
    col2.metric("Live F1 Score", "N/A")
    st.warning("Not enough labeled data for evaluation")

if metrics and metrics["roc_auc"] < 0.7:
    st.error("⚠ ALERT: Model performance dropping!")

st.divider()

# ------------------------------------------------
# Performance History (Accuracy Chart)
# ------------------------------------------------
st.header("📉 Model Performance History")

if not df.empty:

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    performance_df = df.dropna(subset=["actual_label"])

    if len(performance_df) > 5:

        performance_df["correct"] = (
            performance_df["predicted_label"] == performance_df["actual_label"]
        )

        perf_chart = performance_df.groupby("timestamp")["correct"].mean().reset_index()

        fig_perf = px.line(
            perf_chart,
            x="timestamp",
            y="correct",
            title="Prediction Accuracy Over Time",
            color_discrete_sequence=["#22c55e"]
        )

        st.plotly_chart(fig_perf, use_container_width=True)

    else:
        st.info("Not enough labeled data for performance history")

st.divider()

# ------------------------------------------------
# Prediction Analytics
# ------------------------------------------------
st.header("📊 Prediction Analytics")

if not df.empty:

    col1, col2 = st.columns(2)

    # Histogram
    with col1:

        st.subheader("Prediction Probability Distribution")

        fig_prob = px.histogram(
            df,
            x="prediction_probability",
            nbins=30,
            title="Prediction Probability Histogram",
            color_discrete_sequence=["#38bdf8"]
        )

        st.plotly_chart(fig_prob, use_container_width=True)

    # Pie Chart
    with col2:

        st.subheader("Prediction Label Distribution")

        fig_label = px.pie(
            df,
            names="predicted_label",
            title="Predicted Label Distribution",
            color_discrete_sequence=["#22c55e", "#ef4444"]
        )

        st.plotly_chart(fig_label, use_container_width=True)

    # Timeline Line Chart
    st.subheader("Prediction Timeline")

    fig_timeline = px.line(
        df,
        x="timestamp",
        y="prediction_probability",
        title="Prediction Probability Over Time",
        color_discrete_sequence=["#facc15"]
    )

    st.plotly_chart(fig_timeline, use_container_width=True)

    st.subheader("Latest Predictions")
    st.dataframe(df.tail(10), use_container_width=True)

else:
    st.info("No predictions logged yet")

st.divider()

# ------------------------------------------------
# Drift Detection
# ------------------------------------------------
st.header("🧠 Data Drift Monitoring")

if os.path.exists(DATA_FILE):

    X, y = load_and_preprocess(DATA_FILE)

    drift_result = detect_drift(X)

    if drift_result["overall_drift_detected"]:
        st.error("⚠ Data Drift Detected")
    else:
        st.success("No Data Drift Detected")

else:
    st.warning("Dataset not found")

st.divider()

# ------------------------------------------------
# Model Registry
# ------------------------------------------------
st.header("📦 Model Registry")

models = registry.get("models", [])

if models:

    model_df = pd.DataFrame(models)

    st.dataframe(model_df, use_container_width=True)

    fig_auc = px.bar(
        model_df,
        x="version",
        y="roc_auc",
        title="Model Version vs ROC-AUC",
        color_discrete_sequence=["#f97316"]
    )

    st.plotly_chart(fig_auc, use_container_width=True)

else:
    st.info("No models registered")

st.divider()

st.caption("Production MLOps Monitoring System")