# Machine Learning Models

## Transformer Behavioral Autoencoder

- Projects window feature vectors into a latent space with positional encoding.
- Transformer encoder/decoder reconstructs normal sequences.
- Masked MSE reconstruction error → z-normalized → sigmoid anomaly score.
- Trained primarily on normal (non-malicious endpoint) sequences.

## LSTM Behavioral Autoencoder

- Bidirectional-capable stacked LSTM encoder/decoder (batch-first).
- Supports variable-length sequences via packing when masks are provided.
- Same scoring pipeline as the Transformer for comparable hybrid fusion.

## Isolation Forest Baseline

- Classical unsupervised detector on flat behavioral feature vectors.
- Used for comparison against deep temporal models.

## Hybrid Detector

```
final = w_t * score_transformer + w_l * score_lstm (+ optional w_i * score_if)
```

Weights are normalized. Thresholds are calibrated on validation percentiles (not the test set).

## Explainability

SHAP attributions use a GradientBoosting surrogate fitted to anomaly scores on flat features, explained with `TreeExplainer`. This is an intentional approximation for sequence neural nets and is disclosed in API/UI responses.

## Training

```bash
python scripts/train_models.py --synthetic --epochs 12
python scripts/evaluate_models.py
```

Checkpoints land in `ml/checkpoints/<run>/` with `latest.json` pointer.
