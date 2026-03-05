import os
import pandas as pd
import json
from datetime import datetime
from sklearn.metrics import roc_auc_score, f1_score
from src.retrain import auto_retrain


# -------------------------------------------------
# Project paths
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
LOG_FILE = os.path.join(DATA_DIR, "prediction_logs.csv")
REGISTRY_PATH = os.path.join(BASE_DIR, "models", "model_registry.json")

DEGRADATION_THRESHOLD = 0.05


# -------------------------------------------------
# Create log file if missing
# -------------------------------------------------
def initialize_log():

    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(LOG_FILE):

        df = pd.DataFrame(columns=[
            "timestamp",
            "model_version",
            "prediction_probability",
            "predicted_label",
            "actual_label"
        ])

        df.to_csv(LOG_FILE, index=False)


# -------------------------------------------------
# Log prediction
# -------------------------------------------------
def log_prediction(model_version, prediction_probability, predicted_label):

    initialize_log()

    new_entry = {
        "timestamp": datetime.now(),
        "model_version": model_version,
        "prediction_probability": prediction_probability,
        "predicted_label": predicted_label,
        "actual_label": None
    }

    df = pd.read_csv(LOG_FILE)

    df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)

    df.to_csv(LOG_FILE, index=False)

    print("Prediction logged successfully")


# -------------------------------------------------
# Update actual label later
# -------------------------------------------------
def update_actual_label(index, actual_label):

    df = pd.read_csv(LOG_FILE)

    if index < len(df):
        df.loc[index, "actual_label"] = actual_label

    df.to_csv(LOG_FILE, index=False)


# -------------------------------------------------
# Compute live model performance
# -------------------------------------------------
def compute_live_metrics():

    if not os.path.exists(LOG_FILE):
        print("No prediction logs found")
        return None

    df = pd.read_csv(LOG_FILE)

    df = df.dropna(subset=["actual_label"])

    if len(df) < 10:
        print("Not enough labeled data for evaluation")
        return None

    y_true = df["actual_label"].astype(int)
    y_pred_prob = df["prediction_probability"].astype(float)
    y_pred = df["predicted_label"].astype(int)

    roc_auc = roc_auc_score(y_true, y_pred_prob)
    f1 = f1_score(y_true, y_pred)

    metrics = {
        "roc_auc": round(roc_auc, 4),
        "f1_score": round(f1, 4)
    }

    return metrics


# -------------------------------------------------
# Detect performance degradation
# -------------------------------------------------
def check_performance_degradation():

    metrics = compute_live_metrics()

    if metrics is None:
        return

    with open(REGISTRY_PATH, "r") as f:
        registry = json.load(f)

    production_model = registry["production_model"]

    baseline_score = None

    for model in registry["models"]:
        if model["file"] == production_model:
            baseline_score = model["roc_auc"]

    current_score = metrics["roc_auc"]

    print("Baseline ROC-AUC:", baseline_score)
    print("Live ROC-AUC:", current_score)

    if baseline_score is None:
        print("Baseline not available")
        return

    if current_score < baseline_score - DEGRADATION_THRESHOLD:

        print("⚠ MODEL PERFORMANCE DEGRADING")

    else:

        print("Model performance stable")


# -------------------------------------------------
# Monitor and automatically retrain if needed
# -------------------------------------------------
def monitor_and_retrain():

    metrics = compute_live_metrics()

    if metrics is None:
        return "Not enough labeled data"

    with open(REGISTRY_PATH, "r") as f:
        registry = json.load(f)

    production_model = registry["production_model"]

    baseline_score = None

    for model in registry["models"]:
        if model["file"] == production_model:
            baseline_score = model["roc_auc"]

    current_score = metrics["roc_auc"]

    print("Baseline ROC-AUC:", baseline_score)
    print("Live ROC-AUC:", current_score)

    if baseline_score is None:
        return "Baseline not available"

    if current_score < baseline_score - DEGRADATION_THRESHOLD:

        print("⚠ Performance degradation detected")
        print("Triggering automatic retraining...")

        retrain_result = auto_retrain()

        return {
            "status": "retraining_triggered",
            "metrics": metrics,
            "retrain_result": retrain_result
        }

    else:

        return {
            "status": "model_stable",
            "metrics": metrics
        }