"""
transform.py
------------
Step 2 of the ETL pipeline: TRANSFORM.

Job: take the raw data from extract.py and clean it up / reshape it so it's
ready for machine learning.

Simple English summary — what "transform" means here:
1. Fix missing values (e.g. blank total_charges -> fill with 0 or median).
2. Fix data types (e.g. make sure numbers are numbers, not text).
3. Create new, more useful columns (this is called "feature engineering").
   Example: instead of raw tenure in months, we also create a
   "tenure_group" bucket like "0-12 months", "12-24 months", etc.
4. Convert Yes/No and category text columns into a machine-readable form
   later during preprocessing (that part lives in ml/preprocess.py).
"""

import logging
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill or drop missing values."""
    df = df.copy()

    # total_charges sometimes arrives as blank strings -> convert to number
    if "total_charges" in df.columns:
        df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
        df["total_charges"] = df["total_charges"].fillna(df["total_charges"].median())

    if "monthly_charges" in df.columns:
        df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="coerce")
        df["monthly_charges"] = df["monthly_charges"].fillna(df["monthly_charges"].median())

    # drop any row where the target column itself is missing
    if "churn" in df.columns:
        df = df.dropna(subset=["churn"])

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset=["customer_id"]) if "customer_id" in df.columns else df.drop_duplicates()
    logger.info(f"Removed {before - len(df)} duplicate rows.")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create a few extra, useful columns (feature engineering)."""
    df = df.copy()

    if "tenure" in df.columns:
        bins = [-1, 12, 24, 48, np.inf]
        labels = ["0-12mo", "12-24mo", "24-48mo", "48mo+"]
        df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels)

    if {"total_charges", "tenure"}.issubset(df.columns):
        # avoid divide-by-zero for brand-new customers
        df["avg_monthly_spend"] = df["total_charges"] / df["tenure"].replace(0, 1)

    return df


def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    """Main entry point: runs all transform steps in order."""
    logger.info("Starting transformation...")
    df = clean_missing_values(df)
    df = remove_duplicates(df)
    df = add_features(df)
    logger.info(f"Transformation complete. Final shape: {df.shape}")
    return df


if __name__ == "__main__":
    from extract import extract_data

    raw = extract_data()
    clean = transform_data(raw)
    print(clean.head())
    print(clean.dtypes)
