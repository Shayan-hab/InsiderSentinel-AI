"""Load checkpoints and run anomaly inference + alert generation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml.data.features.behavioral import FEATURE_COLUMNS, BehavioralFeatureEngineer
from ml.data.ingestion.schema import UnifiedEvent
from ml.data.preprocessing.pipeline import PreprocessingPipeline
from ml.data.sequences.builder import SequenceBuilder
from ml.explainability.shap_explainer import ShapExplainer
from ml.inference.alerts import AlertEngine, RiskScorer
from ml.models.hybrid_detector import HybridAnomalyDetector
from ml.models.isolation_forest import IsolationForestDetector
from ml.models.lstm_autoencoder import LSTMBehavioralAutoencoder
from ml.models.transformer_autoencoder import TransformerBehavioralAutoencoder

logger = logging.getLogger(__name__)


class InferenceService:
    def __init__(
        self,
        checkpoint_dir: Optional[str | Path] = None,
        risk_thresholds: Optional[dict[str, float]] = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.transformer: Optional[TransformerBehavioralAutoencoder] = None
        self.lstm: Optional[LSTMBehavioralAutoencoder] = None
        self.isolation: Optional[IsolationForestDetector] = None
        self.hybrid: Optional[HybridAnomalyDetector] = None
        self.seq_builder = SequenceBuilder()
        self.explainer = ShapExplainer(FEATURE_COLUMNS)
        self.alert_engine = AlertEngine(
            RiskScorer(**(risk_thresholds or {})) if risk_thresholds else RiskScorer()
        )
        self.loaded = False
        self.run_metadata: dict[str, Any] = {}
        self.last_metrics: dict[str, Any] = {}

    def resolve_latest(self, checkpoint_root: str | Path) -> Path:
        root = Path(checkpoint_root)
        latest = root / "latest.json"
        if latest.exists():
            with latest.open("r", encoding="utf-8") as fh:
                info = json.load(fh)
            return Path(info["path"])
        # fallback: newest directory
        dirs = [p for p in root.iterdir() if p.is_dir()]
        if not dirs:
            raise FileNotFoundError(f"No checkpoints under {root}")
        return sorted(dirs, key=lambda p: p.stat().st_mtime)[-1]

    def load(self, checkpoint_dir: Optional[str | Path] = None) -> None:
        path = Path(checkpoint_dir) if checkpoint_dir else (
            self.resolve_latest(self.checkpoint_dir) if self.checkpoint_dir else None
        )
        if path is None:
            raise FileNotFoundError("No checkpoint directory specified")
        path = Path(path)
        self.checkpoint_dir = path

        self.transformer = TransformerBehavioralAutoencoder.load(path / "transformer.pt")
        self.lstm = LSTMBehavioralAutoencoder.load(path / "lstm.pt")
        iso_path = path / "isolation_forest.joblib"
        self.isolation = IsolationForestDetector.load(iso_path) if iso_path.exists() else None

        self.hybrid = HybridAnomalyDetector(
            transformer=self.transformer,
            lstm=self.lstm,
            isolation_forest=self.isolation,
        )
        hybrid_cfg = path / "hybrid_config.json"
        if hybrid_cfg.exists():
            self.hybrid.load_config(hybrid_cfg)

        scaler_path = path / "sequence_scaler.json"
        if scaler_path.exists():
            with scaler_path.open("r", encoding="utf-8") as fh:
                scaler = json.load(fh)
            self.seq_builder.sequence_length = int(scaler.get("sequence_length", 32))
            if scaler.get("mean") is not None:
                self.seq_builder.scaler_mean = np.asarray(scaler["mean"], dtype=np.float32)
                self.seq_builder.scaler_std = np.asarray(scaler["std"], dtype=np.float32)

        metrics_path = path / "metrics.json"
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as fh:
                self.last_metrics = json.load(fh)

        meta_path = path / "metadata.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as fh:
                self.run_metadata = json.load(fh)

        self.loaded = True
        logger.info("InferenceService loaded from %s", path)

    def fit_explainer_from_features(self, feature_df: pd.DataFrame, scores: np.ndarray) -> None:
        X = feature_df[FEATURE_COLUMNS].fillna(0.0).values
        self.explainer.fit_surrogate(X, scores)

    def score_events(
        self,
        events: list[UnifiedEvent],
        window: str = "1h",
        generate_alerts: bool = True,
        min_score_for_alert: Optional[float] = None,
    ) -> dict[str, Any]:
        if not self.loaded or self.hybrid is None:
            raise RuntimeError("Models not loaded. Call load() first.")

        pre = PreprocessingPipeline()
        # Use transform path with fresh encoders for demo robustness
        df = pre.fit_transform(events)
        engineer = BehavioralFeatureEngineer(window=window)
        feat = engineer.build_window_features(df)
        if feat.empty:
            return {"features": feat, "scores": [], "alerts": []}

        batch = self.seq_builder.build(feat)
        result = self.hybrid.score_numpy(batch.sequences, batch.masks)

        # Fit / refresh explainer on this batch scores (demo-friendly)
        # Align flat features to sequences via endpoint rows
        flat = feat[FEATURE_COLUMNS].fillna(0.0).values
        n = min(len(flat), len(result.hybrid_scores))
        try:
            self.fit_explainer_from_features(feat.iloc[:n], result.hybrid_scores[:n])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not fit SHAP surrogate: %s", exc)

        thr = min_score_for_alert
        if thr is None:
            thr = self.hybrid.threshold

        alerts: list[dict[str, Any]] = []
        score_rows: list[dict[str, Any]] = []
        data_mode = events[0].data_mode if events else "synthetic"

        for i in range(len(batch.employee_ids)):
            emp = batch.employee_ids[i]
            score = float(result.hybrid_scores[i])
            row = {
                "employee_id": emp,
                "window_end": batch.window_ends[i],
                "hybrid_score": score,
                "transformer_score": float(result.transformer_scores[i]),
                "lstm_score": float(result.lstm_scores[i]),
                "predicted_anomaly": int(result.predictions[i]),
                "label": float(batch.labels[i]),
            }
            score_rows.append(row)

            if generate_alerts and score >= thr:
                feat_idx = min(i, len(feat) - 1)
                feat_vec = (
                    feat.iloc[feat_idx][FEATURE_COLUMNS]
                    .apply(pd.to_numeric, errors="coerce")
                    .fillna(0.0)
                    .values
                )
                explanation = self.explainer.explain_instance(
                    feat_vec, anomaly_score=score, employee_id=emp
                )
                category = self.explainer.categorize_anomaly(explanation.top_positive)
                dept = None
                if "department" in df.columns:
                    match = df.loc[df["employee_id"] == emp, "department"]
                    if len(match):
                        dept = str(match.iloc[-1])
                alert = self.alert_engine.create_alert(
                    employee_id=emp,
                    anomaly_score=score,
                    detection_model="HYBRID",
                    anomaly_category=category,
                    explanation=explanation,
                    department=dept,
                    window_end=batch.window_ends[i],
                    data_mode=data_mode,
                    model_scores={
                        "transformer": float(result.transformer_scores[i]),
                        "lstm": float(result.lstm_scores[i]),
                        "hybrid": score,
                    },
                )
                alerts.append(alert)

        return {
            "features": feat,
            "scores": score_rows,
            "alerts": alerts,
            "threshold": thr,
            "data_mode": data_mode,
        }
