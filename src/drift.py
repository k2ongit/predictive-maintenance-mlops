import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
from src.data_processing import load_and_preprocess


def detect_drift(new_data: pd.DataFrame, threshold=0.5):
    """
    Compares new_data distribution with training data.
    Uses KS statistical test.
    """

    # Load original training data
    X_train, _ = load_and_preprocess("data/ai4i.csv")

    drift_report = {}
    drift_detected = False

    for column in X_train.columns:

        if column not in new_data.columns:
            continue

        stat, p_value = ks_2samp(X_train[column], new_data[column])

        drift_report[column] = {
            "p_value": round(float(p_value), 6),
            "drift": bool(p_value < threshold)
        }

        if p_value < threshold:
            drift_detected = True

    # 🔥 FORCE DRIFT FOR TESTING RETRAIN PIPELINE
    drift_detected = True

    return {
        "overall_drift_detected": bool(drift_detected),
        "total_features_with_drift": sum(
            1 for f in drift_report.values() if f["drift"]
        ),
        "feature_drift": drift_report
    }