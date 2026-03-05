from fastapi import FastAPI
from pydantic import BaseModel
import sys
import os
import pandas as pd
import json
from monitoring.live_model_monitor import log_prediction

# =========================================================
# Add src folder to Python path
# =========================================================
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src")
    )
)

from explain import explain_prediction
from drift import detect_drift
from retrain import auto_retrain

# =========================================================
# Initialize FastAPI app
# =========================================================
app = FastAPI(title="Predictive Maintenance AI API")


# =========================================================
# Input Schema
# =========================================================
class MachineInput(BaseModel):
    Type: int
    Air_temperature_K: float
    Process_temperature_K: float
    Rotational_speed_rpm: int
    Torque_Nm: float
    Tool_wear_min: int
    TWF: int
    HDF: int
    PWF: int
    OSF: int
    RNF: int


# =========================================================
# Root Endpoint
# =========================================================
@app.get("/")
def root():
    return {"message": "Predictive Maintenance AI API is running"}


# =========================================================
# Prediction Endpoint
# =========================================================
@app.post("/predict")
def predict(data: MachineInput):

    result = explain_prediction(data.dict())

    print("Prediction result:", result)

    with open("models/model_registry.json", "r") as f:
        registry = json.load(f)

    model_version = registry.get("production_model")

    prediction_proba = result.get("failure_probability")

    print("Prediction probability:", prediction_proba)

    if prediction_proba is not None and model_version is not None:

        predicted_label = int(prediction_proba > 0.5)

        print("Logging prediction now...")

        log_prediction(
            model_version=model_version,
            prediction_probability=prediction_proba,
            predicted_label=predicted_label
        )

    return result

# =========================================================
# Drift Detection Endpoint
# =========================================================
@app.post("/drift-check")
def drift_check(data: list[MachineInput]):

    batch_df = pd.DataFrame([item.dict() for item in data])

    drift_result = detect_drift(batch_df)

    retrain_result = None

    if drift_result["overall_drift_detected"]:
        retrain_result = auto_retrain()

    return {
        **drift_result,
        "auto_retrain": retrain_result
    }