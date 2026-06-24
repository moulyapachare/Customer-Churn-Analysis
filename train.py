"""Train, compare models, and save the best pipeline.

Run as a module from the project root:

    python -m src.train

What it does, step by step:
1. Load + clean the dataset.
2. Stratified train/test split.
3. For each candidate model, build a [preprocessor -> model] pipeline and score
   it with 5-fold cross-validated ROC-AUC on the training set.
4. Pick the model with the best CV score.
5. Refit it on the full training set, evaluate on the held-out test set.
6. Save the fitted pipeline (.joblib), the metrics (.json), and the plots (.png).
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from . import config, data, evaluate
from .models import candidate_models
from .preprocessing import build_preprocessor


def cross_validate_models(X_train, y_train) -> pd.DataFrame:
    """Score every candidate model with cross-validated ROC-AUC."""
    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )

    rows = []
    for name, model in candidate_models().items():
        pipe = Pipeline(
            steps=[("preprocess", build_preprocessor()), ("model", model)]
        )
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(scores.mean(), 4),
                "cv_roc_auc_std": round(scores.std(), 4),
            }
        )
        print(f"  {name:20s} ROC-AUC {scores.mean():.4f} (+/- {scores.std():.4f})")

    return pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False)


def build_best_pipeline(best_name: str) -> Pipeline:
    """Assemble a fresh pipeline for the winning model name."""
    model = candidate_models()[best_name]
    return Pipeline(steps=[("preprocess", build_preprocessor()), ("model", model)])


def main():
    print("1. Loading data ...")
    df = data.load_clean()
    X_train, X_test, y_train, y_test = data.split(df)
    print(f"   train={len(X_train)}  test={len(X_test)}  churn_rate={y_train.mean():.2%}")

    print("2. Comparing models (5-fold CV ROC-AUC) ...")
    leaderboard = cross_validate_models(X_train, y_train)
    best_name = leaderboard.iloc[0]["model"]
    print(f"   winner: {best_name}")

    print("3. Refitting winner on full train set ...")
    pipeline = build_best_pipeline(best_name)
    pipeline.fit(X_train, y_train)

    print("4. Evaluating on held-out test set ...")
    metrics = evaluate.compute_metrics(pipeline, X_test, y_test)
    metrics["model"] = best_name
    metrics["leaderboard"] = leaderboard.to_dict(orient="records")
    print(json.dumps({k: v for k, v in metrics.items() if k != "leaderboard"}, indent=2))
    print(evaluate.text_report(pipeline, X_test, y_test))

    print("5. Saving artifacts ...")
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODEL_FILE)
    evaluate.save_metrics(metrics)
    evaluate.save_confusion_matrix(pipeline, X_test, y_test)
    evaluate.save_roc_curve(pipeline, X_test, y_test)
    print(f"   model  -> {config.MODEL_FILE}")
    print(f"   metrics-> {config.METRICS_FILE}")
    print(f"   figures-> {config.FIGURES_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
