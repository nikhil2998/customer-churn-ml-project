"""
train.py
--------
Trains 3 different models on the churn data, compares them, tracks every
run in MLflow, and saves the best-performing model to model.pkl.

Simple English summary:
1. Split the data into a "training set" (model learns from this) and a
   "test set" (used to check how good the model really is on unseen data).
2. Train three different algorithms:
     - Logistic Regression: a simple, fast, interpretable model.
     - Random Forest: many decision trees voting together.
     - XGBoost: a stronger, often more accurate "boosted trees" model.
3. Score each one and log everything to MLflow.
4. Save whichever model scored highest (by F1 score) as model.pkl, so
   predict.py and the FastAPI app can use it later.
"""

import os
import joblib
import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from preprocess import encode_categoricals, split_features_target, fit_preprocessing
import mlflow_tracker as tracker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")


MODELS = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    "xgboost": XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        eval_metric="logloss", random_state=42
    ),
}


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1_score": f1_score(y_test, preds, zero_division=0),
    }


def train_all_models(X_train, y_train, X_test, y_test):
    """Train every model in MODELS, log to MLflow, return the best one."""
    results = {}
    best_model_name, best_model, best_f1 = None, None, -1

    for name, model in MODELS.items():
        logger.info(f"Training {name}...")
        with tracker.start_run(run_name=name):
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)

            tracker.log_params(model.get_params())
            tracker.log_metrics(metrics)
            tracker.log_model(model)

            results[name] = metrics
            logger.info(f"{name} -> {metrics}")

            if metrics["f1_score"] > best_f1:
                best_f1 = metrics["f1_score"]
                best_model_name = name
                best_model = model

    return best_model_name, best_model, results


def run_training_pipeline():
    import sys
    sys.path.append(os.path.join(BASE_DIR, "..", "etl"))
    from extract import extract_data
    from transform import transform_data

    raw = extract_data()
    clean = transform_data(raw)
    encoded = encode_categoricals(clean)
    X, y = split_features_target(encoded)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # fit scaler + feature selector on TRAIN data only, then apply to test
    X_train_final, y_train = fit_preprocessing(X_train, y_train)
    from preprocess import transform_new_data
    X_test_final = transform_new_data(X_test)

    best_name, best_model, results = train_all_models(X_train_final, y_train, X_test_final, y_test)

    joblib.dump(best_model, MODEL_PATH)
    logger.info(f"Best model: {best_name} (f1_score={results[best_name]['f1_score']:.3f}) saved to {MODEL_PATH}")

    return best_name, results


if __name__ == "__main__":
    run_training_pipeline()
