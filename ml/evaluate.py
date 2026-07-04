"""
evaluate.py
-----------
Loads the already-trained model.pkl and prints a full evaluation report.
Useful for checking model quality without retraining everything.

Simple English summary:
- Accuracy: % of predictions that were correct overall.
- Precision: of everyone we PREDICTED would churn, how many actually did?
- Recall: of everyone who ACTUALLY churned, how many did we catch?
- F1 score: a balance between precision and recall (one single number).
- Confusion matrix: a small table showing correct vs incorrect predictions
  broken down by class.
"""

import os
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

sys.path.append(os.path.join(BASE_DIR, "..", "etl"))
from extract import extract_data
from transform import transform_data
from preprocess import encode_categoricals, split_features_target, transform_new_data


def evaluate_saved_model():
    model = joblib.load(MODEL_PATH)

    raw = extract_data()
    clean = transform_data(raw)
    encoded = encode_categoricals(clean)
    X, y = split_features_target(encoded)

    # use the same split logic as training so the test set matches
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_test_final = transform_new_data(X_test)

    preds = model.predict(X_test_final)

    print("Classification Report:")
    print(classification_report(y_test, preds, zero_division=0))

    print("Confusion Matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(y_test, preds))


if __name__ == "__main__":
    evaluate_saved_model()
