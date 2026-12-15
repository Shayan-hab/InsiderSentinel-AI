"""Evaluation metrics for anomaly detection under class imbalance."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    n = min(len(y_true), len(scores))
    y_true = y_true[:n]
    scores = scores[:n]
    if n == 0:
        return {
            "precision": None,
            "recall": None,
            "f1": None,
            "false_positive_rate": None,
            "roc_auc": None,
            "pr_auc": None,
            "confusion_matrix": None,
            "support_positive": 0,
            "support_negative": 0,
            "threshold": threshold,
            "n_samples": 0,
        }

    y_pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0

    metrics: dict[str, Any] = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": fpr,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support_positive": int(y_true.sum()),
        "support_negative": int((1 - y_true).sum()),
        "threshold": float(threshold),
        "n_samples": int(n),
    }

    # ROC/PR only if both classes present
    if len(np.unique(y_true)) > 1:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        except ValueError:
            metrics["roc_auc"] = None
        try:
            metrics["pr_auc"] = float(average_precision_score(y_true, scores))
        except ValueError:
            metrics["pr_auc"] = None
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
        metrics["note"] = "Only one class present in evaluation labels; AUC undefined."

    return metrics


def evaluate_models(
    results: dict[str, tuple[np.ndarray, np.ndarray, float]],
    output_path: Optional[str | Path] = None,
    data_mode: str = "synthetic",
) -> dict[str, Any]:
    """
    results: mapping model_name -> (y_true, scores, threshold)
    """
    report: dict[str, Any] = {
        "data_mode": data_mode,
        "models": {},
        "disclaimer": (
            "SYNTHETIC DATA — metrics are for demonstration only and must not be "
            "presented as real-world detection performance."
            if data_mode == "synthetic"
            else "CERT evaluation — results depend on available ground-truth labels."
        ),
    }
    for name, (y_true, scores, threshold) in results.items():
        report["models"][name] = compute_classification_metrics(y_true, scores, threshold)

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        logger.info("Wrote evaluation report to %s", path)
    return report
