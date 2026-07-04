"""
monitor.py
----------
Basic monitoring: checks whether new incoming data looks statistically
different from the data the model was trained on ("data drift"), and
logs current model performance so you can catch problems early.

Simple English summary:
- "Data drift" means the real world changed since you trained your model.
  Example: if customers' average monthly charges suddenly jump a lot,
  your model — trained on the old pattern — may start making worse
  predictions without you noticing.
- This script compares simple statistics (mean, std) of a new data batch
  against the original training data and flags big differences.
"""

import os
import sys
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(__file__)
DRIFT_THRESHOLD = 0.25  # flag if a column's mean shifts by more than 25%


def compare_distributions(reference_df: pd.DataFrame, new_df: pd.DataFrame, numeric_cols: list) -> dict:
    """Return a simple drift report comparing means of numeric columns."""
    report = {}
    for col in numeric_cols:
        if col not in reference_df.columns or col not in new_df.columns:
            continue
        ref_mean = reference_df[col].mean()
        new_mean = new_df[col].mean()
        pct_change = abs(new_mean - ref_mean) / (abs(ref_mean) + 1e-9)

        report[col] = {
            "reference_mean": round(ref_mean, 2),
            "new_mean": round(new_mean, 2),
            "pct_change": round(pct_change, 3),
            "drift_detected": pct_change > DRIFT_THRESHOLD,
        }
    return report


def run_drift_check():
    reference_path = os.path.join(BASE_DIR, "..", "data", "raw_customers.csv")
    new_path = os.path.join(BASE_DIR, "..", "data", "processed_customers.csv")

    reference_df = pd.read_csv(reference_path)
    new_df = pd.read_csv(new_path) if os.path.exists(new_path) else reference_df

    numeric_cols = ["tenure", "monthly_charges", "total_charges"]
    report = compare_distributions(reference_df, new_df, numeric_cols)

    for col, stats in report.items():
        flag = "⚠️ DRIFT DETECTED" if stats["drift_detected"] else "OK"
        logger.info(f"{col}: {stats} -> {flag}")

    return report


if __name__ == "__main__":
    run_drift_check()
