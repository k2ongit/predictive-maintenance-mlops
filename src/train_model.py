import joblib
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
from src.data_processing import load_and_preprocess


def train_model(save_model=True, model_path="models/model_v1.pkl"):
    """
    Trains the XGBoost model and optionally saves it.
    Returns trained model object.
    """

    # Load data
    X, y = load_and_preprocess("data/ai4i.csv")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Handle class imbalance
    scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

    # Initialize model
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42
    )

    # Train
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))
    print("ROC-AUC Score:", roc_auc_score(y_test, y_proba))

    # Save model if required
    if save_model:
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, model_path)
        print(f"\nModel saved at {model_path}")

    return model


# Allow manual execution
if __name__ == "__main__":
    train_model()