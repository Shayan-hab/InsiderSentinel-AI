"""Scikit-learn Isolation Forest baseline for behavioral anomaly detection."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)


class IsolationForestDetector:
    """Classical anomaly detection baseline for comparison with deep models."""

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float = 0.05,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.config = {
            "n_estimators": n_estimators,
            "contamination": contamination,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }
        self.model = IsolationForest(**self.config)
        self.threshold: Optional[float] = None
        self.score_mean: float = 0.0
        self.score_std: float = 1.0
        self.feature_names: list[str] = []

    def fit(self, X: np.ndarray, feature_names: Optional[list[str]] = None) -> "IsolationForestDetector":
        X = np.asarray(X, dtype=np.float64)
        if feature_names:
            self.feature_names = list(feature_names)
        self.model.fit(X)
        raw = -self.model.score_samples(X)  # higher = more anomalous
        self.score_mean = float(np.mean(raw))
        self.score_std = float(np.std(raw)) if float(np.std(raw)) > 1e-8 else 1.0
        logger.info(
            "IsolationForest fitted on %s samples (%s features)",
            X.shape[0],
            X.shape[1],
        )
        return self

    def raw_scores(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return -self.model.score_samples(X)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        raw = self.raw_scores(X)
        z = (raw - self.score_mean) / self.score_std
        return 1.0 / (1.0 + np.exp(-z))

    def calibrate_threshold(self, scores: np.ndarray, percentile: float = 95.0) -> float:
        self.threshold = float(np.percentile(scores, percentile))
        return self.threshold

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.anomaly_scores(X)
        thr = self.threshold if self.threshold is not None else 0.75
        return (scores >= thr).astype(np.int32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "config": self.config,
                "threshold": self.threshold,
                "score_mean": self.score_mean,
                "score_std": self.score_std,
                "feature_names": self.feature_names,
            },
            path,
        )
        with path.with_suffix(".json").open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "config": self.config,
                    "threshold": self.threshold,
                    "score_mean": self.score_mean,
                    "score_std": self.score_std,
                    "feature_names": self.feature_names,
                },
                fh,
                indent=2,
            )
        logger.info("Saved IsolationForest to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestDetector":
        path = Path(path)
        payload = joblib.load(path)
        obj = cls(**payload["config"])
        obj.model = payload["model"]
        obj.threshold = payload.get("threshold")
        obj.score_mean = float(payload.get("score_mean", 0.0))
        obj.score_std = float(payload.get("score_std", 1.0))
        obj.feature_names = payload.get("feature_names", [])
        logger.info("Loaded IsolationForest from %s", path)
        return obj
