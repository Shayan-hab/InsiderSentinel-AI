"""LSTM-based behavioral sequence autoencoder / next-step predictor."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class LSTMAutoencoderNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_proj = nn.Linear(hidden_dim, n_features)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, T, F)
            mask: (B, T)
        Returns:
            reconstruction (B, T, F)
        """
        # Pack if mask provided for variable-length efficiency
        if mask is not None:
            lengths = mask.sum(dim=1).clamp_min(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.long(), batch_first=True, enforce_sorted=False
            )
            packed_out, (h_n, c_n) = self.encoder(packed)
            enc_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=x.size(1)
            )
        else:
            enc_out, (h_n, c_n) = self.encoder(x)

        # Repeat final hidden state as decoder input sequence (classic AE pattern)
        # Use encoder outputs as decoder inputs for reconstruction
        dec_out, _ = self.decoder(enc_out, (h_n, c_n))
        return self.output_proj(dec_out)


class LSTMBehavioralAutoencoder:
    """LSTM sequence autoencoder with prediction/reconstruction error scoring."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        device: Optional[str] = None,
    ) -> None:
        self.n_features = n_features
        self.config = {
            "n_features": n_features,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
        }
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = LSTMAutoencoderNet(**self.config).to(self.device)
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
        diff = ((recon - target) ** 2).mean(dim=-1)
        masked = diff * mask
        denom = mask.sum(dim=1).clamp_min(1.0)
        return masked.sum(dim=1) / denom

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
                loss = self._masked_mse(recon, seq, mask).mean()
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
            logger.info("LSTM epoch %d — train=%.6f val=%.6f", epoch, train_loss, val_loss)

            if val_loss + 1e-6 < best_val:
                best_val = val_loss
                stale = 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    logger.info("Early stopping LSTM at epoch %d", epoch)
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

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
        raw = self.reconstruction_errors(dataloader)
        z = (raw - self.score_mean) / self.score_std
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
        logger.info("Saved LSTM checkpoint to %s", path)

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> "LSTMBehavioralAutoencoder":
        path = Path(path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(device=device, **payload["config"])
        obj.model.load_state_dict(payload["state_dict"])
        obj.threshold = payload.get("threshold")
        obj.score_mean = float(payload.get("score_mean", 0.0))
        obj.score_std = float(payload.get("score_std", 1.0))
        obj.training_history = payload.get("training_history", [])
        obj.model.to(obj.device)
        logger.info("Loaded LSTM checkpoint from %s", path)
        return obj

    def forward_numpy(
        self,
        sequences: np.ndarray,
        masks: np.ndarray,
        batch_size: int = 64,
    ) -> np.ndarray:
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
