"""
run_pipeline.py
---------------
Automatically re-runs the full pipeline (ETL -> training) on a schedule,
so the model stays up to date with fresh customer data.

Simple English summary:
Instead of you manually running extract -> transform -> load -> train
every day, this script uses the `schedule` library to do it automatically
at a time you choose (default: every day at 2 AM).

Run it in the background with:
    python scheduler/run_pipeline.py
"""

import os
import sys
import time
import logging
import schedule

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(__file__)
sys.path.append(os.path.join(BASE_DIR, "..", "etl"))
sys.path.append(os.path.join(BASE_DIR, "..", "ml"))


def run_full_pipeline():
    from extract import extract_data
    from transform import transform_data
    from load import load_data
    from train import run_training_pipeline

    logger.info("Scheduled pipeline run started.")
    raw = extract_data()
    clean = transform_data(raw)
    load_data(clean)
    run_training_pipeline()
    logger.info("Scheduled pipeline run finished.")


def start_scheduler(run_time: str = "02:00"):
    schedule.every().day.at(run_time).do(run_full_pipeline)
    logger.info(f"Scheduler started. Pipeline will run daily at {run_time}.")

    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    start_scheduler()
