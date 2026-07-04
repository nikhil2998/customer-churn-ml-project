"""
load.py
-------
Step 3 of the ETL pipeline: LOAD.

Job: take the cleaned/transformed data and save it somewhere the ML code
can pick it up from. In production this writes to a "processed_customers"
table in PostgreSQL. Locally, it also saves a CSV copy so ml/train.py can
run without needing a database connection.

Simple English summary:
- "Load" = save the final clean data so the next stage (model training)
  can use it.
"""

import os
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROCESSED_CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed_customers.csv")


def load_to_csv(df: pd.DataFrame, path: str = PROCESSED_CSV_PATH) -> None:
    """Save the cleaned DataFrame to a CSV file."""
    df.to_csv(path, index=False)
    logger.info(f"Saved {len(df)} rows to {path}")


def load_to_postgres(df: pd.DataFrame, table_name: str = "processed_customers") -> None:
    """Save the cleaned DataFrame into PostgreSQL (replaces the table each run)."""
    from extract import get_db_engine  # reuse the same DB connection logic

    try:
        engine = get_db_engine()
        df.to_sql(table_name, engine, if_exists="replace", index=False)
        logger.info(f"Loaded {len(df)} rows into PostgreSQL table '{table_name}'.")
    except Exception as e:
        logger.warning(f"Could not load to PostgreSQL ({e}). Data was still saved to CSV.")


def load_data(df: pd.DataFrame) -> None:
    """Main entry point: saves data to CSV and tries PostgreSQL too."""
    load_to_csv(df)
    load_to_postgres(df)


if __name__ == "__main__":
    from extract import extract_data
    from transform import transform_data

    raw = extract_data()
    clean = transform_data(raw)
    load_data(clean)
