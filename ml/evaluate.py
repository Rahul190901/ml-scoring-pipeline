"""Evaluation metrics and diagnostic plots.

Accuracy is deliberately reported but never used for model selection: on an
imbalanced problem a model that predicts the majority class every time can
score highly while being useless. PR-AUC (average precision) is the headline
metric because it focuses on performance on the positive class.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # headless backend so plots work in CI/containers
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_proba) -> Dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # Brier score measures probability calibration - a well-ranked model can
        # still be badly calibrated, which matters if scores drive decisions.
        "brier": float(brier_score_loss(y_true, y_proba)),
    }


def best_threshold_by_f1(y_true, y_proba) -> tuple[float, float]:
    """The default 0.5 cutoff is arbitrary on imbalanced data. This picks the
    threshold that maximises F1 on held-out data."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    if len(thresholds) == 0:
        return 0.5, 0.0
    best = int(np.argmax(f1[:-1])) if len(f1) > 1 else 0
    return float(thresholds[best]), float(f1[best])


def save_confusion_matrix(y_true, y_pred, path: str | Path) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def save_pr_curve(y_true, y_proba, path: str | Path) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    baseline = float(np.mean(y_true))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(recall, precision, label=f"PR-AUC = {average_precision_score(y_true, y_proba):.3f}")
    ax.axhline(baseline, linestyle="--", linewidth=1, label=f"baseline = {baseline:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)
