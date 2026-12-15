# Project Status

## Current state

InsiderSentinel-AI is a working end-to-end UEBA demonstration platform:

- Synthetic and CERT-ready data ingestion
- Behavioral feature engineering and baselines
- Transformer + LSTM + Isolation Forest + hybrid detection
- SHAP-based explainability (surrogate model, documented)
- FastAPI backend with JWT auth and WebSocket alerts
- React SOC dashboard
- Docker Compose deployment profile
- Streaming path (PyFlink job + local simulation mode)

## Verified locally

- Unit/integration tests under `tests/`
- Demo training pipeline via `scripts/run_pipeline.py`
- API health endpoint and dashboard login flow

## Not committed (by design)

- `.env` and live secrets
- CERT raw datasets
- Generated synthetic event dumps
- Model checkpoints / weights
- Local SQLite databases
- `node_modules` / `.venv`

## Follow-ups

- Train on CERT r4.2/r5.2 once the licensed archive is available
- Optional full Flink cluster validation beyond simulation mode
- Frontend production build in CI

## Important

Synthetic evaluation metrics are for demonstration only and should not be presented as real-world detection performance.
Anomaly scores indicate investigation-worthy deviations, not proven malicious intent.
