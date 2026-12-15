# Architecture

## Overview

InsiderSentinel-AI is an event-driven UEBA platform:

```mermaid
flowchart LR
  Sources[CERT / Synthetic / JSON ingest] --> Ingest[Event Normalizer]
  Ingest --> Features[Behavioral Feature Engineer]
  Features --> Seq[Sequence Builder]
  Seq --> T[Transformer AE]
  Seq --> L[LSTM AE]
  Features --> IF[Isolation Forest]
  T --> Hybrid[Hybrid Scorer]
  L --> Hybrid
  Hybrid --> SHAP[SHAP Surrogate Explainer]
  Hybrid --> Alerts[Alert Engine]
  SHAP --> Alerts
  Alerts --> API[FastAPI]
  Ingest --> ES[Elasticsearch]
  Alerts --> ES
  API --> UI[React SOC Dashboard]
  Stream[PyFlink / Simulation] --> Features
```

## Component responsibilities

| Component | Responsibility |
|-----------|----------------|
| `ml/data/ingestion` | Unified schema, CERT adapters, synthetic generator |
| `ml/data/features` | Employee-specific window features + baselines |
| `ml/models` | Transformer, LSTM, Isolation Forest, hybrid scoring |
| `ml/explainability` | Surrogate SHAP explanations (documented approximation) |
| `streaming` | PyFlink job + batch simulation using shared operators |
| `backend` | Auth, REST, WebSocket, platform store |
| `frontend` | SOC analyst dashboard |

## Data flow

1. Events are validated/normalized into `UnifiedEvent`.
2. Windowed behavioral features are computed without future leakage.
3. Sequences feed Transformer/LSTM; flat vectors feed Isolation Forest.
4. Normalized scores are combined into a hybrid anomaly score.
5. Thresholded scores produce structured alerts with SHAP attributions.
6. Dashboard consumes FastAPI; Elasticsearch indexes events/alerts when available.

## Design constraints

- Ground-truth labels are evaluation-only and never model inputs.
- Temporal splits prevent future leakage.
- Anomalies indicate investigation-worthy deviations, not proven malice.
- Synthetic mode is always labeled as non-production performance.
