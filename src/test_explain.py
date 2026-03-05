from explain import explain_prediction

# Sample input (must match cleaned column names)
sample_input = {
    "Type": 2,
    "Air_temperature_K": 300,
    "Process_temperature_K": 310,
    "Rotational_speed_rpm": 1500,
    "Torque_Nm": 50,
    "Tool_wear_min": 100,
    "TWF": 0,
    "HDF": 0,
    "PWF": 0,
    "OSF": 0,
    "RNF": 0
}

result = explain_prediction(sample_input)

print("\n=== Prediction Result ===\n")
print(result)