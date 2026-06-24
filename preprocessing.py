"""Build the preprocessing step as a scikit-learn ColumnTransformer.

Why a ColumnTransformer + Pipeline instead of manual encoding?
- The exact same transform runs at train time and at predict time, so there is
  no train/serve skew.
- It serialises into a single .joblib file, so the deployed app only loads one
  object and calls .predict() on a raw dataframe.
- It is the standard, interview-friendly way to do this in scikit-learn.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def build_preprocessor() -> ColumnTransformer:
    """Numeric -> impute + scale. Categorical -> impute + one-hot encode."""
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            # handle_unknown="ignore" -> unseen categories at serve time become
            # all-zeros instead of crashing the prediction.
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, config.NUMERIC_FEATURES),
            ("cat", categorical_pipeline, config.CATEGORICAL_FEATURES),
        ]
    )
