"""Train on stratified splits; select parameters on validation PR-AUC."""
import argparse
import json
from pathlib import Path
import numpy as np
import optuna
import mlflow
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
from churn.data import load_data, CATEGORIES, NUMERIC
from churn.model import ARTIFACTS

def metrics(y, p):
    labels = (p >= 0.5).astype(int)
    return {"pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "precision": float(precision_score(y, labels, zero_division=0)),
            "recall": float(recall_score(y, labels, zero_division=0)),
            "f1": float(f1_score(y, labels, zero_division=0))}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    parser.add_argument("--trials", type=int, default=8)
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    _, x, y = load_data(args.data)
    x_dev, x_test, y_dev, y_test = train_test_split(x, y, test_size=.2, stratify=y, random_state=42)
    x_train, x_val, y_train, y_val = train_test_split(x_dev, y_dev, test_size=.25, stratify=y_dev, random_state=42)
    preprocess = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                                   ("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORIES))])
    baseline = make_pipeline(preprocess, LogisticRegression(max_iter=2000, random_state=42))
    baseline.fit(x_train, y_train)
    validation_baseline = metrics(y_val, baseline.predict_proba(x_val)[:, 1])
    common = dict(loss_function="Logloss", verbose=False, random_seed=42, thread_count=4,
                  allow_writing_files=False, cat_features=list(CATEGORIES))
    def objective(trial):
        params = dict(iterations=trial.suggest_int("iterations", 350, 850, step=250),
                      depth=trial.suggest_int("depth", 4, 7),
                      learning_rate=trial.suggest_float("learning_rate", .025, .12, log=True),
                      l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 2, 12))
        model = CatBoostClassifier(**common, **params)
        model.fit(x_train, y_train)
        return average_precision_score(y_val, model.predict_proba(x_val)[:, 1])
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=args.trials)
    model = CatBoostClassifier(**common, **study.best_params)
    model.fit(x_dev, y_dev)
    baseline.fit(x_dev, y_dev)
    test = metrics(y_test, model.predict_proba(x_test)[:, 1])
    baseline_test = metrics(y_test, baseline.predict_proba(x_test)[:, 1])
    report = {"rows": len(x), "test_rows": len(x_test), "positive_rate": float(y.mean()),
              "split": "60% train / 20% validation / 20% test; refit on 80% development",
              "threshold": .5, "catboost_test": test, "logistic_test": baseline_test,
              "logistic_validation": validation_baseline, "best_validation_pr_auc": study.best_value,
              "parameters": study.best_params}
    model.save_model(str(ARTIFACTS / "model.cbm"))
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Example profiles are drawn from the development set, with IDs and demographics excluded.
    x_dev.sample(n=40, random_state=12).to_json(ARTIFACTS / "examples.json", orient="records", indent=2)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("customer-churn")
    with mlflow.start_run():
        mlflow.log_params(study.best_params)
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
        mlflow.log_metrics({f"baseline_test_{k}": v for k, v in baseline_test.items()})
        mlflow.log_metric("validation_pr_auc", study.best_value)
        mlflow.log_artifact(str(ARTIFACTS / "metrics.json"))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

