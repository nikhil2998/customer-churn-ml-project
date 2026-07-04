"""
test_pipeline.py
-----------------
Basic automated tests using pytest.

Simple English summary:
Tests are small pieces of code that check your other code actually works
the way you expect — automatically, without you clicking through the app
by hand every time. These run automatically in CI/CD (see ci_cd.yml)
every time you push code to GitHub.

Run locally with:
    pytest tests/
"""

import os
import sys
import pandas as pd

BASE_DIR = os.path.dirname(__file__)
sys.path.append(os.path.join(BASE_DIR, "..", "etl"))
sys.path.append(os.path.join(BASE_DIR, "..", "ml"))

from extract import extract_data          # noqa: E402
from transform import transform_data      # noqa: E402


def test_extract_returns_dataframe():
    df = extract_data()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_transform_has_no_missing_target():
    df = extract_data()
    clean = transform_data(df)
    assert clean["churn"].isnull().sum() == 0


def test_transform_adds_tenure_group():
    df = extract_data()
    clean = transform_data(df)
    assert "tenure_group" in clean.columns


def test_prediction_output_format():
    model_path = os.path.join(BASE_DIR, "..", "ml", "model.pkl")
    if not os.path.exists(model_path):
        # skip if the model hasn't been trained yet in this environment
        return

    from predict import predict_churn
    sample = {
        "gender": "Female", "senior_citizen": 0, "tenure": 5,
        "contract": "Month-to-month", "monthly_charges": 60.0,
        "total_charges": 300.0, "internet_service": "DSL",
        "tech_support": "Yes",
    }
    result = predict_churn(sample)
    assert "churn_prediction" in result
    assert "churn_probability" in result
    assert result["churn_prediction"] in [0, 1]
    assert 0.0 <= result["churn_probability"] <= 1.0
