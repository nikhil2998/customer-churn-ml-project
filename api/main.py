"""
main.py
-------
FastAPI application that serves the churn model in real time.

Simple English summary:
- FastAPI is a Python web framework: it lets other programs (or a web
  page) send it data over HTTP and get an answer back instantly.
- We expose one page (the HTML form) and one API endpoint (/predict)
  that returns a churn prediction as JSON.

Run locally with:
    uvicorn api.main:app --reload --port 8000
Then open http://localhost:8000 in your browser.
"""

import os
import sys

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

BASE_DIR = os.path.dirname(__file__)
sys.path.append(os.path.join(BASE_DIR, "..", "ml"))
from predict import predict_churn  # noqa: E402

app = FastAPI(title="Customer Churn Prediction API")

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


class CustomerInput(BaseModel):
    gender: str
    senior_citizen: int
    tenure: int
    contract: str
    monthly_charges: float
    total_charges: float
    internet_service: str
    tech_support: str


@app.get("/")
def home(request: Request):
    """Serve the simple HTML form for manual testing."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
def health_check():
    """Simple endpoint used by monitoring/Docker to check the app is alive."""
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: CustomerInput):
    """Main prediction endpoint. Send customer details, get a churn result."""
    result = predict_churn(customer.model_dump())
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
