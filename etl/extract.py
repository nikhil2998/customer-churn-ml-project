"""
extract.py
----------
Step 1 of the ETL pipeline: EXTRACT.

Job: pull raw customer data out of PostgreSQL (or a CSV, for local testing
when there's no database set up yet) and return it as a pandas DataFrame.

Simple English summary:
- "Extract" just means "go get the data from wherever it lives".
- In production this reads from PostgreSQL using the connection details
  stored in your .env file.
- If the database isn't reachable (e.g. you're just testing on your laptop),
  it falls back to reading data/raw_customers.csv so the pipeline still runs.
"""

import os
import logging
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()  # reads variables from your .env file

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Where to fall back to if the DB isn't available
FALLBACK_CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw_customers.csv")


def get_db_engine():
    """
    Build a SQLAlchemy engine from environment variables.
    Example .env values:
        DB_HOST=localhost
        DB_PORT=5432
        DB_NAME=churn_db
        DB_USER=postgres
        DB_PASSWORD=yourpassword
    """
    db_user = os.getenv("DB_USER")
    db_password = os.getenv("DB_PASSWORD")
    db_host = os.getenv("DB_HOST", "localhost")
    db_port = os.getenv("DB_PORT", "5432")
    db_name = os.getenv("DB_NAME")

    conn_str = f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
    return create_engine(conn_str)


def extract_from_postgres(query: str = "SELECT * FROM customers;") -> pd.DataFrame:
    """Run a SQL query against PostgreSQL and return a DataFrame."""
    engine = get_db_engine()
    logger.info("Connecting to PostgreSQL and running extraction query...")
    df = pd.read_sql(query, engine)
    logger.info(f"Extracted {len(df)} rows from PostgreSQL.")
    return df


def extract_from_csv(path: str = FALLBACK_CSV_PATH) -> pd.DataFrame:
    """Fallback: read raw data from a local CSV file."""
    logger.info(f"Reading fallback CSV file: {path}")
    df = pd.read_csv(path)
    logger.info(f"Extracted {len(df)} rows from CSV.")
    return df


def extract_data() -> pd.DataFrame:
    """
    Main entry point used by the rest of the pipeline.
    Tries PostgreSQL first, falls back to CSV if the DB call fails.
    """
    try:
        return extract_from_postgres()
    except Exception as e:
        logger.warning(f"PostgreSQL extraction failed ({e}). Falling back to CSV.")
        return extract_from_csv()


if __name__ == "__main__":
    data = extract_data()
    print(data.head())
    print(f"Shape: {data.shape}")
