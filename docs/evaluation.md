# Evaluation

## Principles

- Train unsupervised models on normal behavior.
- Use ground-truth / synthetic malicious labels for evaluation only.
- Temporal train/validation/test splits.
- Calibrate thresholds on validation data — never on the test set.
- Report precision, recall, F1, FPR, ROC-AUC, PR-AUC, confusion matrix when both classes exist.

## Commands

```bash
python scripts/train_models.py --synthetic
python scripts/evaluate_models.py --output data/processed/evaluation_report.json
```

## Zero-day framing

Withholding selected scenarios from training/validation is supported conceptually by the temporal/normal-only training strategy. The system does **not** claim guaranteed zero-day detection. Unseen behavioral deviations may raise anomaly scores; analysts must investigate.
