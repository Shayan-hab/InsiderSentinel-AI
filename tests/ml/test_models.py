"""ML model forward-pass, checkpoint, and hybrid scoring tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.models.hybrid_detector import HybridAnomalyDetector
from ml.models.isolation_forest import IsolationForestDetector
from ml.models.lstm_autoencoder import LSTMBehavioralAutoencoder
from ml.models.transformer_autoencoder import TransformerBehavioralAutoencoder


def _tiny_loader(n=16, t=8, f=10, batch=8):
    seq = torch.randn(n, t, f)
    mask = torch.ones(n, t)
    labels = torch.zeros(n)
    ds = TensorDataset(seq, mask, labels)
    return DataLoader(ds, batch_size=batch), f


def test_transformer_forward_and_checkpoint(tmp_path):
    loader, f = _tiny_loader()
    model = TransformerBehavioralAutoencoder(n_features=f, d_model=32, nhead=2, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=64, device="cpu")
    hist = model.fit(loader, epochs=1)
    assert len(hist) == 1
    scores = model.anomaly_scores(loader)
    assert len(scores) == 16
    assert np.all((scores >= 0) & (scores <= 1))
    path = tmp_path / "transformer.pt"
    model.save(path)
    loaded = TransformerBehavioralAutoencoder.load(path, device="cpu")
    scores2 = loaded.anomaly_scores(loader)
    assert np.allclose(scores, scores2, atol=1e-5)


def test_lstm_forward_and_checkpoint(tmp_path):
    loader, f = _tiny_loader()
    model = LSTMBehavioralAutoencoder(n_features=f, hidden_dim=32, num_layers=1, device="cpu")
    model.fit(loader, epochs=1)
    scores = model.anomaly_scores(loader)
    assert len(scores) == 16
    path = tmp_path / "lstm.pt"
    model.save(path)
    loaded = LSTMBehavioralAutoencoder.load(path, device="cpu")
    assert np.allclose(scores, loaded.anomaly_scores(loader), atol=1e-5)


def test_isolation_forest_and_hybrid():
    X = np.random.randn(100, 12)
    iso = IsolationForestDetector(n_estimators=50)
    iso.fit(X)
    scores = iso.anomaly_scores(X)
    assert len(scores) == 100

    loader, f = _tiny_loader(n=20, f=12)
    t = TransformerBehavioralAutoencoder(n_features=f, d_model=32, nhead=2, num_encoder_layers=1, num_decoder_layers=1, device="cpu")
    l = LSTMBehavioralAutoencoder(n_features=f, hidden_dim=32, num_layers=1, device="cpu")
    t.fit(loader, epochs=1)
    l.fit(loader, epochs=1)
    hybrid = HybridAnomalyDetector(transformer=t, lstm=l, transformer_weight=0.6, lstm_weight=0.4, threshold=0.5)
    result = hybrid.score(loader)
    assert len(result.hybrid_scores) == 20
    assert np.all(result.hybrid_scores >= 0)
