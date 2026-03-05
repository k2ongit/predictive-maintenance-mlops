import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess(path):

    df = pd.read_csv(path)

    # Clean column names (remove special characters)
    df.columns = (
        df.columns
        .str.replace("[", "", regex=False)
        .str.replace("]", "", regex=False)
        .str.replace(" ", "_")
    )

    # Encode Type
    if df["Type"].dtype == "object":
        le = LabelEncoder()
        df["Type"] = le.fit_transform(df["Type"])

    # Drop unused columns
    df = df.drop(["UDI", "Product_ID"], axis=1)

    y = df["Machine_failure"]
    X = df.drop("Machine_failure", axis=1)

    return X, y