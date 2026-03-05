import json
import os
from datetime import datetime

REGISTRY_PATH = "models/model_registry.json"


def load_registry():
    if not os.path.exists(REGISTRY_PATH):
        return {"current_version": 1, "models": []}

    with open(REGISTRY_PATH, "r") as f:
        return json.load(f)


def save_registry(registry):
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=4)


def register_new_model(version, roc_auc):
    registry = load_registry()

    model_entry = {
        "version": version,
        "file": f"model_v{version}.pkl",
        "roc_auc": roc_auc,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    registry["models"].append(model_entry)
    registry["current_version"] = version

    save_registry(registry)


def get_current_model_file():
    registry = load_registry()
    version = registry["current_version"]
    return f"models/model_v{version}.pkl"