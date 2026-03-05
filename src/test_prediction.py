import joblib
import pandas as pd
from src.data_processing import load_and_preprocess

# Load model
model = joblib.load("models/model_v1.pkl")

# Load one sample
X, y = load_and_preprocess("data/ai4i.csv")

sample = X.iloc[[0]]

prob = model.predict_proba(sample)[0][1]

print("Failure Probability:", prob)