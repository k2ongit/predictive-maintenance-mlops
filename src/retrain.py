import os
import joblib
from datetime import datetime
from src.train_model import train_model
from src.model_registry import register_new_model, load_registry

MODEL_DIR = "models"


def auto_retrain():
    """
    Retrains model and saves with version increment.
    Also registers model in enterprise model registry.
    """

    try:
        # Ensure models directory exists
        os.makedirs(MODEL_DIR, exist_ok=True)

        # Load registry to determine next version
        registry = load_registry()
        current_version = registry.get("current_version", 1)
        new_version = current_version + 1

        model_path = os.path.join(MODEL_DIR, f"model_v{new_version}.pkl")

        print(f"Retraining model → Saving as model_v{new_version}.pkl")

        # Train model
        model = train_model()

        # Save model
        joblib.dump(model, model_path)

        # Optional: If your train_model() returns roc_auc, use it
        # If not, we register with None
        roc_auc = None
        if isinstance(model, dict) and "roc_auc" in model:
            roc_auc = model["roc_auc"]

        # Register model in registry
        register_new_model(new_version, roc_auc)

        print(f"New model registered as model_v{new_version}.pkl")

        # Log retraining
        with open("retrain_log.txt", "a") as log:
            log.write(
                f"{datetime.now()} → Model retrained → version {new_version}\n"
            )

        return {
            "retrained": True,
            "new_model_version": new_version
        }

    except Exception as e:
        print("Retraining failed:", str(e))
        return {
            "retrained": False,
            "error": str(e)
        }