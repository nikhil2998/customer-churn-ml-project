"""
predict.py
----------
Loads the trained model and produces a churn prediction for ONE new
customer. This is the function the FastAPI app (api/main.py) calls.

Simple English summary:
1. Take the raw input (e.g. from a web form or API request).
2. Run it through the exact same cleaning + encoding + scaling steps
   used during training (very important — the model expects the data
   to look the same way it did when it learned).
3. Ask the model for a prediction: will this customer churn (1) or
   stay (0)? Also return the probability, e.g. "78% likely to churn".
"""

import os
import sys
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

sys.path.append(os.path.join(BASE_DIR, "..", "etl"))
from transform import add_features
from preprocess import encode_categoricals, transform_new_data

_model = None  # loaded lazily, once, and reused for every request


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_churn(customer: dict) -> dict:
    """
    customer: a dict of raw customer fields, e.g.
        {
            "gender": "Female", "senior_citizen": 0, "tenure": 5,
            "contract": "Month-to-month", "monthly_charges": 70.5,
            "total_charges": 350.0, "internet_service": "Fiber optic",
            "tech_support": "No"
        }
    Returns: {"churn_prediction": 0 or 1, "churn_probability": float}
    """
    model = get_model()

    df = pd.DataFrame([customer])
    df = add_features(df)
    df = encode_categoricals(df)

    # transform_new_data handles aligning this row's columns against the
    # exact columns/order the scaler+selector were fitted on
    X_final = transform_new_data(df)

    prediction = model.predict(X_final)[0]
    probability = model.predict_proba(X_final)[0][1]

    return {
        "churn_prediction": int(prediction),
        "churn_probability": round(float(probability), 3),
    }


if __name__ == "__main__":
    sample_customer = {
        "gender": "Female", "senior_citizen": 0, "tenure": 3,
        "contract": "Month-to-month", "monthly_charges": 85.0,
        "total_charges": 255.0, "internet_service": "Fiber optic",
        "tech_support": "No",
    }
    print(predict_churn(sample_customer))
