from pathlib import Path
import pandas as pd

SOURCE = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORIES = {
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
}
FEATURES = NUMERIC + list(CATEGORIES)

def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Select model inputs and normalize numeric values without learning from test data."""
    result = frame[FEATURES].copy()
    for col in NUMERIC:
        result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0).astype(float)
    for col in CATEGORIES:
        result[col] = result[col].fillna("Unknown").astype(str)
    return result

def load_data(path: str | Path | None = None):
    df = pd.read_csv(path or SOURCE)
    if not set(FEATURES + ["Churn"]).issubset(df.columns):
        raise ValueError("Dataset is missing required columns")
    if not df["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Unexpected churn labels")
    return df, prepare(df), df["Churn"].eq("Yes").astype(int)

