"""Hybrid anomaly detection combining Transformer and LSTM scores.

Final Score = (Transformer × w_t) + (LSTM × w_l)

Scores are normalized before combination. Isolation Forest can be included
as an optional third component for ensemble comparison.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from torch.utils.data import DataLoader

from ml.models.isolation_forest import IsolationForestDetector
from ml.models.lstm_autoencoder import LSTMBehavioralAutoencoder
from ml.models.transformer_autoencoder import TransformerBehavioralAutoencoder

logger = logging.getLogger(__name__)


@dataclass
class HybridResult:
    transformer_scores: np.ndarray
    lstm_scores: np.ndarray
    isolation_scores: Optional[np.ndarray]
    hybrid_scores: np.ndarray
    predictions: np.ndarray


class HybridAnomalyDetector:
    def __init__(
        self,
        transformer: Optional[TransformerBehavioralAutoencoder] = None,
        lstm: Optional[LSTMBehavioralAutoencoder] = None,
        isolation_forest: Optional[IsolationForestDetector] = None,
        transformer_weight: float = 0.5,
        lstm_weight: float = 0.5,
        isolation_weight: float = 0.0,
        threshold: float = 0.75,
    ) -> None:
        self.transformer = transformer
        self.lstm = lstm
        self.isolation_forest = isolation_forest
        self.transformer_weight = transformer_weight
        self.lstm_weight = lstm_weight
        self.isolation_weight = isolation_weight
        self.threshold = threshold
        self._normalize_weights()

    def _normalize_weights(self) -> None:
        total = self.transformer_weight + self.lstm_weight + self.isolation_weight
        if total <= 0:
            self.transformer_weight, self.lstm_weight, self.isolation_weight = 0.5, 0.5, 0.0
            return
        self.transformer_weight /= total
        self.lstm_weight /= total
        self.isolation_weight /= total

    def score(
        self,
        dataloader: DataLoader,
        flat_features: Optional[np.ndarray] = None,
    ) -> HybridResult:
        if self.transformer is None or self.lstm is None:
            raise RuntimeError("Transformer and LSTM models are required for hybrid scoring.")

        t_scores = self.transformer.anomaly_scores(dataloader)
        l_scores = self.lstm.anomaly_scores(dataloader)

        iso_scores = None
        if self.isolation_forest is not None and flat_features is not None and self.isolation_weight > 0:
            iso_scores = self.isolation_forest.anomaly_scores(flat_features)
            # Align lengths if needed (use last-window features per sequence)
            if len(iso_scores) != len(t_scores):
                logger.warning(
                    "Isolation Forest feature rows (%d) != sequence scores (%d); truncating to min",
                    len(iso_scores),
                    len(t_scores),
                )
                n = min(len(iso_scores), len(t_scores))
                t_scores = t_scores[:n]
                l_scores = l_scores[:n]
                iso_scores = iso_scores[:n]

        hybrid = self.transformer_weight * t_scores + self.lstm_weight * l_scores
        if iso_scores is not None:
            hybrid = hybrid + self.isolation_weight * iso_scores

        preds = (hybrid >= self.threshold).astype(np.int32)
        return HybridResult(
            transformer_scores=t_scores,
            lstm_scores=l_scores,
            isolation_scores=iso_scores,
            hybrid_scores=hybrid,
            predictions=preds,
        )

    def score_numpy(
        self,
        sequences: np.ndarray,
        masks: np.ndarray,
        flat_features: Optional[np.ndarray] = None,
    ) -> HybridResult:
        if self.transformer is None or self.lstm is None:
            raise RuntimeError("Transformer and LSTM models are required for hybrid scoring.")
        t_scores = self.transformer.forward_numpy(sequences, masks)
        l_scores = self.lstm.forward_numpy(sequences, masks)
        iso_scores = None
        if self.isolation_forest is not None and flat_features is not None and self.isolation_weight > 0:
            iso_scores = self.isolation_forest.anomaly_scores(flat_features)
            n = min(len(iso_scores), len(t_scores))
            t_scores, l_scores, iso_scores = t_scores[:n], l_scores[:n], iso_scores[:n]
        hybrid = self.transformer_weight * t_scores + self.lstm_weight * l_scores
        if iso_scores is not None:
            hybrid = hybrid + self.isolation_weight * iso_scores
        preds = (hybrid >= self.threshold).astype(np.int32)
        return HybridResult(
            transformer_scores=t_scores,
            lstm_scores=l_scores,
            isolation_scores=iso_scores,
            hybrid_scores=hybrid,
            predictions=preds,
        )

    def calibrate_threshold(self, scores: np.ndarray, percentile: float = 95.0) -> float:
        self.threshold = float(np.percentile(scores, percentile))
        return self.threshold

    def save_config(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "transformer_weight": self.transformer_weight,
                    "lstm_weight": self.lstm_weight,
                    "isolation_weight": self.isolation_weight,
                    "threshold": self.threshold,
                },
                fh,
                indent=2,
            )

    def load_config(self, path: str | Path) -> None:
        with Path(path).open("r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.transformer_weight = float(cfg.get("transformer_weight", 0.5))
        self.lstm_weight = float(cfg.get("lstm_weight", 0.5))
        self.isolation_weight = float(cfg.get("isolation_weight", 0.0))
        self.threshold = float(cfg.get("threshold", 0.75))
        self._normalize_weights()
