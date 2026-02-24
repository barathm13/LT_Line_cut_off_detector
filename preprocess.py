import pandas as pd

def load_and_preprocess(path: str):
    """
    Load dataset and preprocess features/labels.
    Returns X (features), y (target).
    """
    df = pd.read_excel(path) if path.endswith(".xlsx") else pd.read_csv(path)

    # Features
    X = df[["tilt", "current", "voltage", "vibration", "frequency", "weather"]].copy()
    y = df["fault_type"]

    # One-hot encode categorical feature (weather)
    X = pd.get_dummies(X, columns=["weather"], drop_first=True)

    return X, y
