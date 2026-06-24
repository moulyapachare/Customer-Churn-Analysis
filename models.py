"""The set of candidate models we benchmark.

We train several classifiers and let the data pick the winner instead of
assuming Random Forest is best (the IBM original only tried Random Forest).
`class_weight="balanced"` matters here: churners are the minority class
(~27%), so we tell the models to care about them more.
"""

from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from . import config


def candidate_models() -> dict:
    """Return name -> estimator for every model we want to compare."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            class_weight="balanced",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            random_state=config.RANDOM_STATE,
        ),
    }
