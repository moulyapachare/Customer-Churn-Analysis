"""Load and clean the Telco churn dataset.

The only real data-quality issue in this dataset is the `TotalCharges` column:
new customers (tenure = 0) have a blank string instead of a number, so pandas
reads the whole column as text. We coerce it to numeric and fill the blanks.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path=None) -> pd.DataFrame:
    """Read the raw CSV exactly as shipped."""
    path = path or config.RAW_DATA_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download it first (see data/README.md) and place it in data/raw/."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known data issues and normalise the target to 0/1."""
    df = df.copy()

    # TotalCharges has blank strings for tenure-0 customers -> make it numeric.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Drop the id column, it carries no signal.
    if config.ID_COLUMN in df.columns:
        df = df.drop(columns=[config.ID_COLUMN])

    # Target: "Yes"/"No" -> 1/0.
    if df[config.TARGET].dtype == object:
        df[config.TARGET] = (df[config.TARGET].str.strip() == "Yes").astype(int)

    return df


def load_clean(path=None) -> pd.DataFrame:
    """Convenience: load raw + clean in one call."""
    return clean(load_raw(path))


def split(df: pd.DataFrame):
    """Stratified train/test split on the cleaned dataframe.

    Returns X_train, X_test, y_train, y_test.
    """
    X = df[config.FEATURE_COLUMNS]
    y = df[config.TARGET]
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
