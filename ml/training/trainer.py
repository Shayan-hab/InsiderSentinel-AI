"""End-to-end training orchestration for Transformer, LSTM, and Isolation Forest."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml.data.features.baselines import BaselineManager
from ml.data.features.behavioral import FEATURE_COLUMNS, BehavioralFeatureEngineer
from ml.data.ingestion.schema import UnifiedEvent
from ml.data.ingestion.synthetic import SyntheticDataGenerator
from ml.data.preprocessing.pipeline import PreprocessingPipeline
from ml.data.sequences.builder import SequenceBuilder
from ml.models.hybrid_detector import HybridAnomalyDetector
from ml.models.isolation_forest import IsolationForestDetector
from ml.models.lstm_autoencoder import LSTMBehavioralAutoencoder
from ml.models.transformer_autoencoder import TransformerBehavioralAutoencoder

logger = logging.getLogger(__name__)


@dataclass
class TrainingArtifacts:
    checkpoint_dir: Path
    transformer_path: Path
    lstm_path: Path
    isolation_path: Path
    hybrid_config_path: Path
    baselines_path: Path
    metrics_path: Path
    metadata: dict[str, Any]


class ModelTrainer:
    def __init__(
        self,
        checkpoint_dir: str | Path = "ml/checkpoints",
        sequence_length: int = 32,
        batch_size: int = 64,
        epochs: int = 15,
        device: str = "cpu",
        transformer_weight: float = 0.5,
        lstm_weight: float = 0.5,
        window: str = "1h",
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.device = device
        self.transformer_weight = transformer_weight
        self.lstm_weight = lstm_weight
        self.window = window

    def prepare_from_events(
        self,
        events: list[UnifiedEvent],
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> dict[str, Any]:
        pre = PreprocessingPipeline()
        df = pre.fit_transform(events)
        split = pre.temporal_split(df, train_ratio=train_ratio, val_ratio=val_ratio)

        # Baselines from training events only
        baseline_mgr = BaselineManager()
        baseline_mgr.fit_from_events(split.train)

        engineer = BehavioralFeatureEngineer(window=self.window)
        train_feat = engineer.build_window_features(split.train)
        # Freeze seen resources / update baselines carefully on val/test without refitting scaler later leakage
        val_feat = engineer.build_window_features(split.validation)
        test_feat = engineer.build_window_features(split.test)
        baseline_mgr.update_from_features(train_feat)

        seq_builder = SequenceBuilder(sequence_length=self.sequence_length)
        # Fit scaler on train features only
        seq_builder.fit_scaler(train_feat)

        train_seq = seq_builder.build_normal_only(train_feat)  # unsupervised: normal endpoints
        val_seq = seq_builder.build(val_feat)
        test_seq = seq_builder.build(test_feat)

        # Flat features for Isolation Forest — last window vector; train on normal only
        train_flat = train_feat.loc[~train_feat["is_malicious"].astype(bool), FEATURE_COLUMNS].fillna(0.0).values
        if len(train_flat) == 0:
            train_flat = train_feat[FEATURE_COLUMNS].fillna(0.0).values

        return {
            "events_df": df,
            "split": split,
            "train_feat": train_feat,
            "val_feat": val_feat,
            "test_feat": test_feat,
            "train_seq": train_seq,
            "val_seq": val_seq,
            "test_seq": test_seq,
            "train_flat": train_flat,
            "seq_builder": seq_builder,
            "baseline_mgr": baseline_mgr,
            "engineer": engineer,
            "preprocessor": pre,
        }

    def train(
        self,
        events: list[UnifiedEvent],
        run_name: Optional[str] = None,
    ) -> TrainingArtifacts:
        run_name = run_name or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
        run_dir = self.checkpoint_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        prepared = self.prepare_from_events(events)
        train_seq = prepared["train_seq"]
        val_seq = prepared["val_seq"]
        test_seq = prepared["test_seq"]
        n_features = len(FEATURE_COLUMNS)

        train_loader = prepared["seq_builder"].dataloader(train_seq, batch_size=self.batch_size, shuffle=True)
        val_loader = prepared["seq_builder"].dataloader(val_seq, batch_size=self.batch_size, shuffle=False)
        test_loader = prepared["seq_builder"].dataloader(test_seq, batch_size=self.batch_size, shuffle=False)

        # Transformer
        transformer = TransformerBehavioralAutoencoder(
            n_features=n_features,
            device=self.device,
            max_len=max(128, self.sequence_length),
        )
        transformer.fit(train_loader, val_dataloader=val_loader, epochs=self.epochs)
        t_val_scores = transformer.anomaly_scores(val_loader)
        transformer.calibrate_threshold(t_val_scores, percentile=95.0)
        t_path = run_dir / "transformer.pt"
        transformer.save(t_path)

        # LSTM
        lstm = LSTMBehavioralAutoencoder(n_features=n_features, device=self.device)
        lstm.fit(train_loader, val_dataloader=val_loader, epochs=self.epochs)
        l_val_scores = lstm.anomaly_scores(val_loader)
        lstm.calibrate_threshold(l_val_scores, percentile=95.0)
        l_path = run_dir / "lstm.pt"
        lstm.save(l_path)

        # Isolation Forest
        iso = IsolationForestDetector()
        iso.fit(prepared["train_flat"], feature_names=FEATURE_COLUMNS)
        # Use endpoint features from val sequences for threshold (aligned approximately)
        val_flat = prepared["val_feat"][FEATURE_COLUMNS].fillna(0.0).values
        if len(val_flat):
            iso_val = iso.anomaly_scores(val_flat)
            iso.calibrate_threshold(iso_val, percentile=95.0)
        iso_path = run_dir / "isolation_forest.joblib"
        iso.save(iso_path)

        # Hybrid
        hybrid = HybridAnomalyDetector(
            transformer=transformer,
            lstm=lstm,
            isolation_forest=iso,
            transformer_weight=self.transformer_weight,
            lstm_weight=self.lstm_weight,
            isolation_weight=0.0,
        )
        hybrid_val = hybrid.score(val_loader)
        hybrid.calibrate_threshold(hybrid_val.hybrid_scores, percentile=95.0)
        hybrid_path = run_dir / "hybrid_config.json"
        hybrid.save_config(hybrid_path)

        # Baselines
        baselines_path = run_dir / "baselines.json"
        prepared["baseline_mgr"].save(baselines_path)

        # Quick eval metrics on test (detailed eval in evaluation module)
        from ml.evaluation.metrics import compute_classification_metrics

        hybrid_test = hybrid.score(test_loader)
        y_true = test_seq.labels.astype(int)
        metrics = {
            "transformer": compute_classification_metrics(y_true, transformer.anomaly_scores(test_loader), transformer.threshold or 0.75),
            "lstm": compute_classification_metrics(y_true, lstm.anomaly_scores(test_loader), lstm.threshold or 0.75),
            "hybrid": compute_classification_metrics(y_true, hybrid_test.hybrid_scores, hybrid.threshold),
            "data_mode": events[0].data_mode if events else "unknown",
            "n_train_sequences": len(train_seq.employee_ids),
            "n_val_sequences": len(val_seq.employee_ids),
            "n_test_sequences": len(test_seq.employee_ids),
            "warning": (
                "SYNTHETIC evaluation — not real-world performance"
                if events and events[0].data_mode == "synthetic"
                else None
            ),
        }
        if len(val_flat) and len(prepared["test_feat"]):
            test_flat = prepared["test_feat"][FEATURE_COLUMNS].fillna(0.0).values
            # Isolation forest evaluated at feature-window level
            iso_scores = iso.anomaly_scores(test_flat)
            iso_labels = prepared["test_feat"]["is_malicious"].astype(int).values
            metrics["isolation_forest"] = compute_classification_metrics(
                iso_labels, iso_scores, iso.threshold or 0.75
            )

        metrics_path = run_dir / "metrics.json"
        with metrics_path.open("w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2, default=str)

        # Save scaler stats
        scaler_path = run_dir / "sequence_scaler.json"
        with scaler_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "mean": prepared["seq_builder"].scaler_mean.tolist() if prepared["seq_builder"].scaler_mean is not None else None,
                    "std": prepared["seq_builder"].scaler_std.tolist() if prepared["seq_builder"].scaler_std is not None else None,
                    "feature_columns": FEATURE_COLUMNS,
                    "sequence_length": self.sequence_length,
                },
                fh,
                indent=2,
            )

        # Pointer to latest
        latest = self.checkpoint_dir / "latest.json"
        with latest.open("w", encoding="utf-8") as fh:
            json.dump({"run_name": run_name, "path": str(run_dir)}, fh, indent=2)

        metadata = {
            "run_name": run_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "device": self.device,
            "epochs": self.epochs,
            "metrics": metrics,
        }
        with (run_dir / "metadata.json").open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, default=str)

        logger.info("Training complete: %s", run_dir)
        return TrainingArtifacts(
            checkpoint_dir=run_dir,
            transformer_path=t_path,
            lstm_path=l_path,
            isolation_path=iso_path,
            hybrid_config_path=hybrid_path,
            baselines_path=baselines_path,
            metrics_path=metrics_path,
            metadata=metadata,
        )

    def train_synthetic_demo(
        self,
        num_employees: int = 40,
        days: int = 21,
        epochs: Optional[int] = None,
    ) -> TrainingArtifacts:
        if epochs is not None:
            self.epochs = epochs
        gen = SyntheticDataGenerator(num_employees=num_employees, days=days, seed=42)
        events = gen.generate()
        return self.train(events, run_name="synthetic_demo")
