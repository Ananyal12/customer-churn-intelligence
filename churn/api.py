from functools import lru_cache
from fastapi import FastAPI, HTTPException
import pandas as pd
from churn.model import load_model, predict, explain, validate_record, recommendations
from churn.data import FEATURES

app = FastAPI(title="Churn Intelligence API", version="1.0.0")

@lru_cache
def model():
    return load_model()

@app.get("/health")
def health():
    model()
    return {"status": "ok"}

@app.post("/predict")
def score(record: dict):
    try:
        validate_record(record)
        frame = pd.DataFrame([record])
        probability = float(predict(model(), frame)[0])
        contributions = dict(zip(FEATURES, map(float, explain(model(), frame)[0])))
        return {"churn_probability": probability, "shap_log_odds": contributions,
                "suggested_actions": recommendations(record)}
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

