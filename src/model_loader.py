import joblib
from src.model_registry import get_current_model_file

_model_cache = None


def load_latest_model():
    global _model_cache

    model_path = get_current_model_file()

    if _model_cache is None:
        print(f"Loading latest model → {model_path}")
        _model_cache = joblib.load(model_path)

    return _model_cache