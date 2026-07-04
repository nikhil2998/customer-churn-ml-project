"""
mlflow_tracker.py
------------------
A small helper module that wraps MLflow logging so train.py stays clean.

Simple English summary:
MLflow is a tool that remembers every experiment you run: which model,
which settings (parameters), and how well it performed (metrics). Think of
it as a lab notebook that never forgets. Later you can open the MLflow UI
and compare all your runs side by side.
"""

import mlflow
import mlflow.sklearn
import mlflow.xgboost
from xgboost import XGBClassifier

EXPERIMENT_NAME = "customer_churn_prediction"


def start_run(run_name: str):
    """Start a new MLflow run under our project's experiment."""
    mlflow.set_experiment(EXPERIMENT_NAME)
    return mlflow.start_run(run_name=run_name)


def log_params(params: dict):
    """Log model settings, e.g. {'n_estimators': 100, 'max_depth': 5}."""
    mlflow.log_params(params)


def log_metrics(metrics: dict):
    """Log performance numbers, e.g. {'accuracy': 0.84, 'f1_score': 0.79}."""
    mlflow.log_metrics(metrics)


def log_model(model, artifact_path: str = "model"):
    """
    Save the trained model itself as an MLflow artifact.
    XGBoost models need their own logger (mlflow.xgboost) - the generic
    sklearn logger doesn't trust XGBoost's internal objects by default.
    """
    if isinstance(model, XGBClassifier):
        mlflow.xgboost.log_model(model, artifact_path)
    else:
        mlflow.sklearn.log_model(model, artifact_path)


def end_run():
    mlflow.end_run()
