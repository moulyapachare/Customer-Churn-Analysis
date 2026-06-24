"""End-to-end smoke test: build the pipeline, fit on synthetic data, predict.

Proves the preprocessing + model wiring works without needing the real dataset
or a long training run.
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.models import candidate_models
from src.preprocessing import build_preprocessor


def _synthetic(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "tenure": rng.integers(0, 72, n),
            "MonthlyCharges": rng.uniform(20, 120, n),
            "TotalCharges": rng.uniform(0, 8000, n),
            "SeniorCitizen": rng.integers(0, 2, n),
            "gender": rng.choice(["Female", "Male"], n),
            "Partner": rng.choice(["Yes", "No"], n),
            "Dependents": rng.choice(["Yes", "No"], n),
            "PhoneService": rng.choice(["Yes", "No"], n),
            "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
            "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
            "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
            "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n),
            "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
            "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
            "StreamingTV": rng.choice(["Yes", "No", "No internet service"], n),
            "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
            "PaperlessBilling": rng.choice(["Yes", "No"], n),
            "PaymentMethod": rng.choice(
                ["Electronic check", "Mailed check",
                 "Bank transfer (automatic)", "Credit card (automatic)"], n
            ),
        }
    )
    # Target loosely tied to tenure so the model has something to learn.
    y = (df["tenure"] < 12).astype(int)
    return df[config.FEATURE_COLUMNS], y


def test_pipeline_fits_and_predicts():
    X, y = _synthetic()
    pipe = Pipeline(
        steps=[("preprocess", build_preprocessor()),
               ("model", candidate_models()["logistic_regression"])]
    )
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_pipeline_handles_unseen_category():
    """handle_unknown='ignore' should keep predict from crashing on new values."""
    X, y = _synthetic()
    pipe = Pipeline(
        steps=[("preprocess", build_preprocessor()),
               ("model", candidate_models()["logistic_regression"])]
    )
    pipe.fit(X, y)
    new = X.iloc[[0]].copy()
    new["PaymentMethod"] = "Crypto wallet"  # never seen in training
    pred = pipe.predict(new)
    assert pred.shape == (1,)
