import shap
import pandas as pd
from src.model_loader import load_latest_model


def explain_prediction(input_data: dict):
    """
    input_data: dictionary of feature values
    returns structured explanation dictionary
    """

    # 🔥 Load latest model dynamically
    model = load_latest_model()

    # 🔥 Create SHAP explainer for this model
    explainer = shap.TreeExplainer(model)

    # Convert to DataFrame
    df = pd.DataFrame([input_data])

    # Ensure column order matches training
    df = df[model.feature_names_in_]

    # Predict probability
    probability = model.predict_proba(df)[0][1]

    # Compute SHAP values
    shap_values = explainer.shap_values(df)[0]

    # Build explanation dataframe
    explanation_df = pd.DataFrame({
        "feature": df.columns,
-
        "shap_value": shap_values
    })

    explanation_df["abs_value"] = explanation_df["shap_value"].abs()
    explanation_df = explanation_df.sort_values(by="abs_value", ascending=False)

    # Top 5 features
    top_features = []

    for _, row in explanation_df.head(5).iterrows():
        direction = "increase_risk" if row["shap_value"] > 0 else "decrease_risk"

        top_features.append({
            "feature": row["feature"],
            "impact": round(float(row["shap_value"]), 4),
            "direction": direction
        })

    # Risk level classification
    if probability < 0.3:
        risk_level = "Low"
        recommended_action = "Continue normal operation"
        urgency_level = "Low"
        maintenance_flag = False

    elif probability < 0.6:
        risk_level = "Medium"
        recommended_action = "Schedule preventive maintenance"
        urgency_level = "Moderate"
        maintenance_flag = True

    else:
        risk_level = "High"
        recommended_action = "Immediate inspection required"
        urgency_level = "Critical"
        maintenance_flag = True

    return {
        "failure_probability": round(float(probability), 6),
        "risk_level": risk_level,
        "recommended_action": recommended_action,
        "urgency_level": urgency_level,
        "maintenance_flag": maintenance_flag,
        "top_features": top_features
    }