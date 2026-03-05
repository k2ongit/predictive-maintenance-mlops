import pandas as pd
from drift import detect_drift
from src.data_processing import load_and_preprocess

# Load original dataset
X, _ = load_and_preprocess("data/ai4i.csv")

# Simulate new incoming data (take small random sample)
new_data = X.sample(200, random_state=45)

result = detect_drift(new_data)

print("\n=== Drift Detection Result ===\n")
print(result)