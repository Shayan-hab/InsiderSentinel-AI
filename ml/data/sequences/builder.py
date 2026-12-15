"""Build padded/masked employee behavioral sequences for Transformer and LSTM models."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ml.data.features.behavioral import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


@dataclass
class SequenceBatch:
    """Container for model-ready sequence tensors."""

    sequences: np.ndarray  # (N, T, F)
    masks: np.ndarray  # (N, T) 1=valid, 0=pad
    labels: np.ndarray  # (N,) malicious window label (eval only)
    employee_ids: list[str]
    window_ends: list[str]
    feature_names: list[str]


class SequenceDataset(Dataset):
    def __init__(self, sequences: np.ndarray, masks: np.ndarray, labels: np.ndarray) -> None:
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.masks = torch.tensor(masks, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.masks[idx], self.labels[idx]


class SequenceBuilder:
    """Convert windowed behavioral features into fixed-length sequences per employee."""

    def __init__(self, sequence_length: int = 32, feature_columns: Optional[list[str]] = None) -> None:
        self.sequence_length = sequence_length
        self.feature_columns = feature_columns or list(FEATURE_COLUMNS)
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_std: Optional[np.ndarray] = None

    def fit_scaler(self, feature_df: pd.DataFrame) -> None:
        matrix = feature_df[self.feature_columns].astype(np.float32).fillna(0.0).values
        self.scaler_mean = matrix.mean(axis=0)
        self.scaler_std = matrix.std(axis=0)
        self.scaler_std[self.scaler_std < 1e-6] = 1.0

    def transform_matrix(self, matrix: np.ndarray) -> np.ndarray:
        if self.scaler_mean is None or self.scaler_std is None:
            return matrix.astype(np.float32)
        return ((matrix - self.scaler_mean) / self.scaler_std).astype(np.float32)

    def build(self, feature_df: pd.DataFrame, stride: int = 1) -> SequenceBatch:
        """Create sliding sequences ending at each window (causal)."""
        if feature_df.empty:
            return SequenceBatch(
                sequences=np.zeros((0, self.sequence_length, len(self.feature_columns)), dtype=np.float32),
                masks=np.zeros((0, self.sequence_length), dtype=np.float32),
                labels=np.zeros((0,), dtype=np.float32),
                employee_ids=[],
                window_ends=[],
                feature_names=list(self.feature_columns),
            )

        if self.scaler_mean is None:
            self.fit_scaler(feature_df)

        seqs: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        labels: list[float] = []
        employee_ids: list[str] = []
        window_ends: list[str] = []

        for employee_id, edf in feature_df.groupby("employee_id", sort=False):
            edf = edf.sort_values("window_start").reset_index(drop=True)
            matrix = edf[self.feature_columns].astype(np.float32).fillna(0.0).values
            matrix = self.transform_matrix(matrix)
            mal = (
                edf["is_malicious"].astype(float).values
                if "is_malicious" in edf.columns
                else np.zeros(len(edf), dtype=np.float32)
            )
            ends = edf["window_end"].astype(str).tolist() if "window_end" in edf.columns else [""] * len(edf)

            for i in range(0, len(edf), stride):
                start = max(0, i - self.sequence_length + 1)
                window = matrix[start : i + 1]
                label = float(mal[i])
                t = window.shape[0]
                padded = np.zeros((self.sequence_length, len(self.feature_columns)), dtype=np.float32)
                mask = np.zeros((self.sequence_length,), dtype=np.float32)
                padded[-t:] = window
                mask[-t:] = 1.0
                seqs.append(padded)
                masks.append(mask)
                labels.append(label)
                employee_ids.append(str(employee_id))
                window_ends.append(ends[i])

        batch = SequenceBatch(
            sequences=np.stack(seqs) if seqs else np.zeros((0, self.sequence_length, len(self.feature_columns)), dtype=np.float32),
            masks=np.stack(masks) if masks else np.zeros((0, self.sequence_length), dtype=np.float32),
            labels=np.asarray(labels, dtype=np.float32),
            employee_ids=employee_ids,
            window_ends=window_ends,
            feature_names=list(self.feature_columns),
        )
        logger.info(
            "Built %d sequences (length=%d, features=%d)",
            len(batch.employee_ids),
            self.sequence_length,
            len(self.feature_columns),
        )
        return batch

    def build_normal_only(self, feature_df: pd.DataFrame, stride: int = 1) -> SequenceBatch:
        """Training helper: keep sequences whose endpoint window is not labeled malicious."""
        batch = self.build(feature_df, stride=stride)
        if len(batch.labels) == 0:
            return batch
        keep = batch.labels < 0.5
        return SequenceBatch(
            sequences=batch.sequences[keep],
            masks=batch.masks[keep],
            labels=batch.labels[keep],
            employee_ids=[e for e, k in zip(batch.employee_ids, keep) if k],
            window_ends=[w for w, k in zip(batch.window_ends, keep) if k],
            feature_names=batch.feature_names,
        )

    def dataloader(
        self,
        batch: SequenceBatch,
        batch_size: int = 64,
        shuffle: bool = True,
    ) -> DataLoader:
        ds = SequenceDataset(batch.sequences, batch.masks, batch.labels)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
