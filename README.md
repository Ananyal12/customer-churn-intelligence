# Customer Churn Intelligence

An end-to-end telecom churn prediction portfolio project with an interactive Streamlit dashboard and FastAPI endpoint.

## What it does

- Scores customer profiles with a CatBoost classifier.
- Explains predictions with CatBoost's SHAP values on the log-odds scale.
- Prioritizes outreach using adjustable risk thresholds and revenue scenarios.
- Compares a logistic regression baseline with the tuned model on a held-out test set.
- Tracks training parameters and metrics in local MLflow.

## Run locally

Use Python 3.12 and install the runtime dependencies.

```bash
pip install -r requirements.txt
streamlit run app.py
```

For the API, run `uvicorn churn.api:app --reload`. Visit `/docs` for the interactive API documentation. POST a JSON object containing all feature fields from one record in `artifacts/examples.json` to `/predict`.

## Reproduce training

```bash
pip install -r requirements-train.txt
python -m scripts.train --trials 4
python -m pytest -q
```

Training downloads the [IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d). Alternatively pass `--data path/to/Telco-Customer-Churn.csv`. The pipeline uses stratified 60/20/20 splits, tunes on validation average precision, refits on the development set, and evaluates once on the test set. See [metrics](artifacts/metrics.json) for results and parameters. The trained model and 40 example profiles are included for immediate demo use. Customer IDs, gender and senior-citizen indicators are excluded from model inputs.

## Architecture

```text
IBM sample → preprocessing → train/validation/test
                         → Optuna + CatBoost → model + metrics
                         → logistic baseline → comparison
model → FastAPI / Streamlit → risk, SHAP, outreach scenarios
```

The SQL example in `sql/portfolio.sql` aggregates scored customers by contract. The dashboard uses pandas for its interactive aggregation.

## Deployment

Deploy `app.py` on Streamlit Community Cloud with this repository's main branch, or build the included Docker image.

```bash
docker build -t churn-intelligence .
docker run --rm -p 8501:8501 churn-intelligence
```

## Limitations

The dataset is a historical sample with a binary churn label. A random split cannot establish future performance. Revenue at risk is probability × monthly charges × selected months and assumes constant charges. Suggested actions are heuristic and require human review. No intervention uplift or causal effect has been measured. Production use requires temporal validation, calibration checks, monitoring and appropriate data governance.

## Measured results

On the held-out 1,409-customer test set, CatBoost achieved ROC-AUC **0.845** and average precision **0.666**. Logistic regression achieved ROC-AUC **0.841** and average precision **0.632**. At a 0.5 threshold, CatBoost precision was 0.666 and recall was 0.527. These are offline sample results.
