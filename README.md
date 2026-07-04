# Customer Churn Prediction Pipeline

An end-to-end machine learning pipeline that predicts whether a customer
will churn (leave) or stay, built with Python and PostgreSQL.

## What "end-to-end" means (simple English)

The project covers the *whole* journey of data, from raw database rows
all the way to a live prediction API:

```
PostgreSQL / CSV  --->  ETL  --->  ML Training  --->  Saved Model  --->  FastAPI  --->  Prediction
```

## Folder structure

```
ML_PROJECT_3/
├── api/                  # FastAPI app - serves predictions in real time
│   ├── main.py
│   ├── static/           # CSS + JS for the demo web form
│   └── templates/        # HTML page
├── etl/                  # Extract, Transform, Load - prepares raw data
│   ├── extract.py
│   ├── transform.py
│   └── load.py
├── ml/                   # Model training, evaluation, prediction
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── mlflow_tracker.py
├── scheduler/            # Automatically re-runs the pipeline on a schedule
│   └── run_pipeline.py
├── monitoring/           # Checks for data drift after deployment
│   └── monitor.py
├── tests/                # Automated tests (pytest)
│   └── test_pipeline.py
├── data/                 # Sample data (replace with your real DB table)
├── .github/workflows/    # CI/CD automation (GitHub Actions)
├── Dockerfile
├── requirements.txt
├── .env.example
└── .gitignore
```

## How to run it locally — step by step

**1. Clone and set up a virtual environment**
```bash
git clone <your-repo-url>
cd ML_PROJECT_3
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

**2. Set up your environment variables**
```bash
cp .env.example .env
# then edit .env with your real PostgreSQL credentials
```
> Note: if PostgreSQL isn't set up yet, the pipeline automatically falls
> back to the sample CSV in `data/raw_customers.csv` so you can still run
> everything.

**3. Run the ETL pipeline**
```bash
python etl/extract.py
python etl/transform.py
python etl/load.py
```

**4. Train the models**
```bash
python ml/train.py
```
This trains Logistic Regression, Random Forest, and XGBoost, logs every
run to MLflow, and saves the best one as `ml/model.pkl`.

**5. View experiments in MLflow**
```bash
mlflow ui
```
Then open http://localhost:5000 in your browser.

**6. Evaluate the saved model**
```bash
python ml/evaluate.py
```

**7. Run the prediction API**
```bash
uvicorn api.main:app --reload --port 8000
```
Open http://localhost:8000 to try the web form, or call the API directly:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "senior_citizen": 0, "tenure": 5,
  "contract": "Month-to-month", "monthly_charges": 70.5,
  "total_charges": 350.0, "internet_service": "Fiber optic",
  "tech_support": "No"
}'
```

**8. Run tests**
```bash
pytest tests/ -v
```

**9. Run with Docker (optional)**
```bash
docker build -t churn-prediction-app .
docker run -p 8000:8000 churn-prediction-app
```

## Tech stack

Python • SQL • PostgreSQL • Pandas • Scikit-learn • XGBoost • Power BI •
MLflow • Docker • FastAPI • GitHub Actions • ETL • EDA

## Notes for uploading to GitHub

- Do **not** commit your real `.env` file (it's already in `.gitignore`).
- The `venv/`, `mlruns/`, and `__pycache__/` folders are also excluded —
  they're machine-specific and shouldn't be pushed.
- If you want your trained `model.pkl` included in the repo, remove those
  lines from `.gitignore` first.
