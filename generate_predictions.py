import random
import pandas as pd
from datetime import datetime, timedelta
import os

# Path to prediction logs
LOG_FILE = "data/prediction_logs.csv"

# Load existing logs
if os.path.exists(LOG_FILE):
    df = pd.read_csv(LOG_FILE)
else:
    df = pd.DataFrame(columns=[
        "timestamp",
        "model_version",
        "prediction_probability",
        "predicted_label",
        "actual_label"
    ])

rows = []

start_time = datetime.now()

for i in range(100):

    prob = round(random.uniform(0.01, 0.99), 3)

    predicted = 1 if prob > 0.5 else 0

    actual = random.choice([0,1])

    rows.append({
        "timestamp": start_time + timedelta(seconds=i*30),
        "model_version": "model_v3.pkl",
        "prediction_probability": prob,
        "predicted_label": predicted,
        "actual_label": actual
    })

new_df = pd.DataFrame(rows)

df = pd.concat([df, new_df], ignore_index=True)

df.to_csv(LOG_FILE, index=False)

print("100 predictions generated successfully")