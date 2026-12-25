from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from churn.data import FEATURES, CATEGORIES, NUMERIC, prepare

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

def load_model():
    model = CatBoostClassifier()
    model.load_model(str(ARTIFACTS / "model.cbm"))
    return model

def predict(model, frame):
    data = prepare(frame)
    return model.predict_proba(data)[:, 1]

def explain(model, frame):
    data = prepare(frame)
    pool = Pool(data, cat_features=list(CATEGORIES))
    # CatBoost computes SHAP values on the raw log-odds scale.
    return model.get_feature_importance(pool, type="ShapValues")[:, :-1]

def validate_record(record):
    if set(record) != set(FEATURES):
        raise ValueError("Provide exactly the required model features")
    for col in NUMERIC:
        value = record[col]
        if not isinstance(value, (float, int)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{col} must be a finite non-negative number")
    if record["tenure"] > 120:
        raise ValueError("Tenure must be at most 120 months")
    for col, values in CATEGORIES.items():
        if record[col] not in values:
            raise ValueError(f"Invalid value for {col}")
    return record

def recommendations(record):
    actions = []
    if record["Contract"] == "Month-to-month":
        actions.append("Offer a voluntary longer-term plan with a clear price comparison.")
    if record["InternetService"] != "No" and record["TechSupport"] == "No":
        actions.append("Offer a support check-in and discuss technical assistance.")
    if record["MonthlyCharges"] >= 80:
        actions.append("Review plan fit and available lower-cost options.")
    return actions or ["Check customer satisfaction and review service needs."]

