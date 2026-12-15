"""Transformer-based behavioral sequence autoencoder for anomaly detection.

Architecture:
  Input sequences -> Feature projection -> Positional encoding
  -> Transformer encoder -> latent -> Transformer decoder
  -> Reconstruction -> masked MSE reconstruction error -> anomaly score
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerAutoencoderNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        self.output_proj = nn.Linear(d_model, n_features)
        self.query_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, F)
            mask: (B, T) with 1=valid, 0=pad
        Returns:
            reconstruction (B, T, F)
        """
        b, t, _ = x.shape
        h = self.input_proj(x) * math.sqrt(self.d_model)
        h = self.pos_encoder(h)

        src_key_padding_mask = None
        if mask is not None:
            src_key_padding_mask = mask <= 0  # True where padded

        memory = self.encoder(h, src_key_padding_mask=src_key_padding_mask)
        tgt = self.query_embed[:, :t, :].expand(b, -1, -1)
        tgt = self.pos_encoder(tgt)
        decoded = self.decoder(
            tgt,
            memory,
            tgt_key_padding_mask=src_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.output_proj(decoded)


class TransformerBehavioralAutoencoder:
    """Trainable Transformer autoencoder with reconstruction-error anomaly scoring."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_len: int = 128,
        device: Optional[str] = None,
    ) -> None:
        self.n_features = n_features
        self.config = {
            "n_features": n_features,
            "d_model": d_model,
            "nhead": nhead,
            "num_encoder_layers": num_encoder_layers,
            "num_decoder_layers": num_decoder_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "max_len": max_len,
        }
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = TransformerAutoencoderNet(**self.config).to(self.device)
        self.threshold: Optional[float] = None
        self.score_mean: float = 0.0
        self.score_std: float = 1.0
        self.training_history: list[dict[str, float]] = []

    def _masked_mse(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # mask: (B, T)
        diff = (recon - target) ** 2
        diff = diff.mean(dim=-1)  # (B, T)
        masked = diff * mask
        denom = mask.sum(dim=1).clamp_min(1.0)
        return masked.sum(dim=1) / denom  # (B,)

    def fit(
        self,
        dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        epochs: int = 20,
        lr: float = 1e-3,
        patience: int = 5,
    ) -> list[dict[str, float]]:
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        best_val = float("inf")
        stale = 0
        best_state = None
        self.training_history = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            train_losses = []
            for seq, mask, _ in dataloader:
                seq = seq.to(self.device)
                mask = mask.to(self.device)
                optimizer.zero_grad()
                recon = self.model(seq, mask)
                per_sample = self._masked_mse(recon, seq, mask)
                loss = per_sample.mean()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_losses.append(loss.item())

            train_loss = float(np.mean(train_losses)) if train_losses else 0.0
            val_loss = train_loss
            if val_dataloader is not None:
                val_scores = self.reconstruction_errors(val_dataloader)
                val_loss = float(np.mean(val_scores)) if len(val_scores) else train_loss

            self.training_history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            logger.info("Transformer epoch %d — train=%.6f val=%.6f", epoch, train_loss, val_loss)

            if val_loss + 1e-6 < best_val:
                best_val = val_loss
                stale = 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        # Calibrate score normalization on training data
        train_scores = self.reconstruction_errors(dataloader)
        self.score_mean = float(np.mean(train_scores)) if len(train_scores) else 0.0
        self.score_std = float(np.std(train_scores)) if len(train_scores) else 1.0
        if self.score_std < 1e-8:
            self.score_std = 1.0
        return self.training_history

    @torch.no_grad()
    def reconstruction_errors(self, dataloader: DataLoader) -> np.ndarray:
        self.model.eval()
        scores: list[np.ndarray] = []
        for seq, mask, _ in dataloader:
            seq = seq.to(self.device)
            mask = mask.to(self.device)
            recon = self.model(seq, mask)
            err = self._masked_mse(recon, seq, mask)
            scores.append(err.cpu().numpy())
        if not scores:
            return np.array([], dtype=np.float64)
        return np.concatenate(scores)

    def anomaly_scores(self, dataloader: DataLoader) -> np.ndarray:
        """Normalized anomaly scores (higher = more anomalous)."""
        raw = self.reconstruction_errors(dataloader)
        z = (raw - self.score_mean) / self.score_std
        # Map to (0, 1) via sigmoid for comparability
        return 1.0 / (1.0 + np.exp(-z))

    def calibrate_threshold(self, scores: np.ndarray, percentile: float = 95.0) -> float:
        self.threshold = float(np.percentile(scores, percentile))
        return self.threshold

    def predict(self, dataloader: DataLoader) -> np.ndarray:
        scores = self.anomaly_scores(dataloader)
        thr = self.threshold if self.threshold is not None else 0.75
        return (scores >= thr).astype(np.int32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config,
            "threshold": self.threshold,
            "score_mean": self.score_mean,
            "score_std": self.score_std,
            "training_history": self.training_history,
            "state_dict": self.model.state_dict(),
        }
        torch.save(payload, path)
        meta = {k: v for k, v in payload.items() if k != "state_dict"}
        with path.with_suffix(".json").open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        logger.info("Saved Transformer checkpoint to %s", path)

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> "TransformerBehavioralAutoencoder":
        path = Path(path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(device=device, **payload["config"])
        obj.model.load_state_dict(payload["state_dict"])
        obj.threshold = payload.get("threshold")
        obj.score_mean = float(payload.get("score_mean", 0.0))
        obj.score_std = float(payload.get("score_std", 1.0))
        obj.training_history = payload.get("training_history", [])
        obj.model.to(obj.device)
        logger.info("Loaded Transformer checkpoint from %s", path)
        return obj

    def forward_numpy(
        self,
        sequences: np.ndarray,
        masks: np.ndarray,
        batch_size: int = 64,
    ) -> np.ndarray:
        """Batch inference from numpy arrays."""
        self.model.eval()
        outs = []
        n = len(sequences)
        for i in range(0, n, batch_size):
            seq = torch.tensor(sequences[i : i + batch_size], dtype=torch.float32, device=self.device)
            mask = torch.tensor(masks[i : i + batch_size], dtype=torch.float32, device=self.device)
            with torch.no_grad():
                recon = self.model(seq, mask)
                err = self._masked_mse(recon, seq, mask).cpu().numpy()
            outs.append(err)
        raw = np.concatenate(outs) if outs else np.array([], dtype=np.float64)
        z = (raw - self.score_mean) / self.score_std
        return 1.0 / (1.0 + np.exp(-z))
