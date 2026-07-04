"""
preprocess.py
-------------
Turns cleaned data into a numeric table a model can actually learn from,
and picks the most useful features.

Simple English summary:
1. Machine learning models only understand numbers, not text like
   "Male"/"Female" or "Yes"/"No". So we convert text columns into numbers
   (this is called "encoding").
2. Different columns can be on very different scales (e.g. tenure is
   0-72, but total_charges is 0-8000). We "scale" everything so the model
   isn't unfairly influenced by big numbers. This is called "scaling".
3. We also pick the most useful columns ("feature selection") so the
   model isn't confused by irrelevant noise.
4. We save the scaler + selector to disk (scaler.pkl, selector.pkl) so we
   apply the *exact same* transformation later, at prediction time.
"""

import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

BASE_DIR = os.path.dirname(__file__)
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
SELECTOR_PATH = os.path.join(BASE_DIR, "selector.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "selected_features.pkl")
ALL_COLUMNS_PATH = os.path.join(BASE_DIR, "all_training_columns.pkl")

TARGET_COL = "churn"
DROP_COLS = ["customer_id"]  # identifiers we never want the model to learn from


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Turn text columns into 0/1 dummy columns (one-hot encoding)."""
    df = df.copy()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return df


def split_features_target(df: pd.DataFrame):
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


def fit_preprocessing(X: pd.DataFrame, y: pd.Series, k: int = 10):
    """
    Fit the scaler and feature selector on TRAINING data only, then save
    them to disk so predict.py can reuse the exact same transformation.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k = min(k, X.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k)
    X_selected = selector.fit_transform(X_scaled, y)

    selected_columns = X.columns[selector.get_support()].tolist()

    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(selector, SELECTOR_PATH)
    joblib.dump(selected_columns, FEATURES_PATH)
    joblib.dump(X.columns.tolist(), ALL_COLUMNS_PATH)  # full column order, needed to align new data later

    X_final = pd.DataFrame(X_selected, columns=selected_columns, index=X.index)
    return X_final, y


def transform_new_data(X: pd.DataFrame) -> pd.DataFrame:
    """
    Apply an ALREADY-FITTED scaler + selector to new/unseen data
    (used during real-time prediction in ml/predict.py).

    Important: X must contain the SAME columns, in the SAME order, as the
    data the scaler was originally fit on. We reindex against the saved
    column list and fill any missing dummy columns (e.g. a category that
    didn't appear in this single row) with 0.
    """
    scaler = joblib.load(SCALER_PATH)
    selector = joblib.load(SELECTOR_PATH)
    selected_columns = joblib.load(FEATURES_PATH)
    all_columns = joblib.load(ALL_COLUMNS_PATH)

    X = X.reindex(columns=all_columns, fill_value=0)

    X_scaled = scaler.transform(X)
    X_selected = selector.transform(X_scaled)
    return pd.DataFrame(X_selected, columns=selected_columns, index=X.index)


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(BASE_DIR, "..", "etl"))
    from extract import extract_data
    from transform import transform_data

    raw = extract_data()
    clean = transform_data(raw)
    encoded = encode_categoricals(clean)
    X, y = split_features_target(encoded)
    X_final, y = fit_preprocessing(X, y)
    print(X_final.head())
    print("Selected features:", list(X_final.columns))
