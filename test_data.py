"""Tests for data cleaning. These run on a tiny synthetic frame, so they need
no downloaded dataset and pass in CI."""

import pandas as pd

from src import config, data


def _toy_raw():
    return pd.DataFrame(
        {
            "customerID": ["0001", "0002"],
            "gender": ["Female", "Male"],
            "SeniorCitizen": [0, 1],
            "Partner": ["Yes", "No"],
            "Dependents": ["No", "No"],
            "tenure": [1, 0],
            "PhoneService": ["Yes", "No"],
            "MultipleLines": ["No", "No phone service"],
            "InternetService": ["DSL", "Fiber optic"],
            "OnlineSecurity": ["No", "No"],
            "OnlineBackup": ["Yes", "No"],
            "DeviceProtection": ["No", "No"],
            "TechSupport": ["No", "No"],
            "StreamingTV": ["No", "Yes"],
            "StreamingMovies": ["No", "Yes"],
            "Contract": ["Month-to-month", "Two year"],
            "PaperlessBilling": ["Yes", "No"],
            "PaymentMethod": ["Electronic check", "Mailed check"],
            "MonthlyCharges": [29.85, 56.95],
            "TotalCharges": ["29.85", " "],  # blank = tenure-0 quirk
            "Churn": ["No", "Yes"],
        }
    )


def test_clean_coerces_total_charges():
    df = data.clean(_toy_raw())
    assert df["TotalCharges"].dtype.kind == "f"
    assert df.loc[1, "TotalCharges"] == 0.0  # blank filled with 0


def test_clean_binarises_target():
    df = data.clean(_toy_raw())
    assert set(df[config.TARGET].unique()) <= {0, 1}
    assert df[config.TARGET].tolist() == [0, 1]


def test_clean_drops_id_column():
    df = data.clean(_toy_raw())
    assert config.ID_COLUMN not in df.columns
