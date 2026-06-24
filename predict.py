"""Load the trained pipeline and score new customers.

Used by the Streamlit app and the Flask API, and runnable on its own:

    python -m src.predict            # scores a built-in sample customer
"""

from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from . import config


@lru_cache(maxsize=1)
def load_pipeline(path=None):
    """Load the fitted pipeline once and cache it."""
    path = path or config.MODEL_FILE
    try:
        return joblib.load(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"No trained model at {path}. Run `python -m src.train` first."
        ) from exc


def predict(records) -> list[dict]:
    """Score one or many customers.

    `records` is a dict or a list of dicts, each holding the feature columns.
    Returns a list of {"churn": 0/1, "churn_probability": float}.
    """
    if isinstance(records, dict):
        records = [records]

    pipeline = load_pipeline()
    X = pd.DataFrame(records)[config.FEATURE_COLUMNS]

    proba = pipeline.predict_proba(X)[:, 1]
    preds = (proba >= 0.5).astype(int)

    return [
        {"churn": int(p), "churn_probability": round(float(pr), 4)}
        for p, pr in zip(preds, proba)
    ]


SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.7,
    "TotalCharges": 190.5,
}


if __name__ == "__main__":
    print(predict(SAMPLE_CUSTOMER))
