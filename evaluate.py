"""Metrics and plots used to judge a trained pipeline.

We report ROC-AUC, precision, recall and F1 (not just accuracy). Accuracy is
misleading on imbalanced data: always predicting "no churn" already scores
~73%, so we lean on recall and ROC-AUC instead.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")  # no display needed, just write files
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import config


def compute_metrics(pipeline, X_test, y_test) -> dict:
    """Return a dict of headline metrics for a fitted pipeline."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    return {
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
    }


def text_report(pipeline, X_test, y_test) -> str:
    """Full sklearn classification report as a string."""
    y_pred = pipeline.predict(X_test)
    return classification_report(y_test, y_pred, target_names=["No Churn", "Churn"])


def save_confusion_matrix(pipeline, X_test, y_test, path=None):
    """Render and save the confusion matrix."""
    path = path or (config.FIGURES_DIR / "confusion_matrix.png")
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        pipeline, X_test, y_test, display_labels=["No Churn", "Churn"], ax=ax, cmap="Blues"
    )
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_roc_curve(pipeline, X_test, y_test, path=None):
    """Render and save the ROC curve."""
    path = path or (config.FIGURES_DIR / "roc_curve.png")
    path.parent.mkdir(parents=True, exist_ok=True)

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_metrics(metrics: dict, path=None):
    """Write the metrics dict to JSON."""
    path = path or config.METRICS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    return path
