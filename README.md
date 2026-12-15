# InsiderSentinel-AI

**Zero-Day Insider Threat Detection & UEBA Platform**

AI-powered User and Entity Behavior Analytics for detecting suspicious employee behavior through temporal deep learning, hybrid anomaly scoring, streaming feature aggregation, and explainable alerts.

> An anomaly score indicates **suspicious behavior requiring investigation**. It does **not** prove malicious intent.

---

## Problem statement

Traditional rule-based security controls depend on known signatures and static thresholds. Insider threats often look like legitimate access that slowly or suddenly diverges from an individual’s normal patterns. InsiderSentinel-AI learns employee-specific behavioral baselines and scores deviations with Transformer and LSTM sequence models, an Isolation Forest baseline, and hybrid fusion.

## Objectives

- Ingest enterprise activity logs (CERT + synthetic demo)
- Engineer employee-specific behavioral features without label/future leakage
- Detect anomalies with Transformer AE, LSTM AE, Isolation Forest, and hybrid scoring
- Explain alerts with SHAP (surrogate, documented approximation)
- Stream window aggregations via PyFlink (with batch simulation fallback)
- Present findings in a professional SOC dashboard

## System architecture

```mermaid
flowchart TB
  subgraph ingest [Ingestion]
    CERT[CERT adapters]
    SYN[Synthetic generator]
    JSON[JSON/CSV ingest]
  end
  subgraph ml [ML Engine]
    FEAT[Feature engineering]
    TR[Transformer AE]
    LSTM[LSTM AE]
    IF[Isolation Forest]
    HY[Hybrid scorer]
    SHAP[SHAP explainer]
  end
  subgraph serve [Serving]
    API[FastAPI + JWT + WS]
    ES[Elasticsearch]
    PG[(PostgreSQL/SQLite)]
    UI[React SOC Dashboard]
  end
  CERT --> FEAT
  SYN --> FEAT
  JSON --> FEAT
  FEAT --> TR & LSTM & IF
  TR & LSTM & IF --> HY --> SHAP --> API
  API --> UI
  API --> ES
  API --> PG
```

## Technology stack

| Layer | Stack |
|-------|-------|
| ML | Python 3.11+, PyTorch, scikit-learn, SHAP |
| Streaming | PyFlink (+ simulation mode) |
| Storage | Elasticsearch, PostgreSQL (SQLite for local demo) |
| Backend | FastAPI, SQLAlchemy, JWT |
| Frontend | React, TypeScript, Tailwind, Recharts |
| Ops | Docker Compose, Pytest |

## Quick start (local demo)

```bash
# 1) Create venv and install
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt

# 2) Generate data + train + score (CPU)
python scripts/run_pipeline.py --employees 40 --days 21 --epochs 8

# 3) Run API
set PYTHONPATH=.
uvicorn backend.app.main:app --reload --port 8000

# 4) Run UI
cd frontend
npm install
npm run dev
```

Open:

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:5173
- Login: use credentials from your local `.env` (see `.env.example`)

The dashboard banner clearly marks **synthetic demonstration mode**.

## Docker deployment

```bash
copy .env.example .env
docker compose up --build
```

Services: backend `:8000`, frontend `:3000`, Postgres `:5432`, Elasticsearch `:9200`, Flink UI `:8081`.

First backend start may train models (CPU) and take several minutes.

## Model training & evaluation

```bash
python scripts/train_models.py --synthetic --epochs 12
python scripts/evaluate_models.py
```

CERT dataset (manual download required):

https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247

```bash
python scripts/download_dataset.py --archive path\to\cert.zip
python scripts/inspect_dataset.py
python scripts/train_models.py --cert-path data/raw/cert
```

## Dashboard pages

1. Security Overview  
2. Employee Monitoring  
3. Employee Behavioral Profile  
4. Security Alerts  
5. Alert Investigation (SHAP + timeline + analyst workflow)  
6. Behavioral Analytics  
7. ML Model Performance (real metrics / empty state — never faked)  
8. System Monitoring  

## Streaming

- Flink job: `streaming/flink/jobs/behavioral_window_job.py`
- Simulation (default locally):

```bash
python -m streaming.simulation.batch_simulator --input data/synthetic/events.jsonl
```

## Testing

```bash
pytest tests -q
```

## Documentation

- [Architecture](docs/architecture.md)
- [Data pipeline](docs/data_pipeline.md)
- [ML models](docs/ml_models.md)
- [API](docs/api_documentation.md)
- [Evaluation](docs/evaluation.md)
- [Project status](PROJECT_STATUS.md)

## Limitations

- CERT HTTP logs are huge; disabled by default during development loads.
- SHAP explains a surrogate of anomaly scores, not exact Transformer attention.
- Local demo uses SQLite + in-memory store when Postgres/ES are down.
- Synthetic metrics are for demonstration only.
- No autonomous enforcement actions (disable accounts, etc.).

## Future improvements

- Online continual baseline updates with drift detection
- GPU training profiles and model registry
- Richer CERT scenario-level lead-time metrics
- Alert correlation graphs across employees/devices

## License / ethics

Released under the [MIT License](LICENSE).

Use only for defensive security research and authorized monitoring. Employee behavioral data is sensitive — apply organizational policy, least privilege, and legal requirements.

## Author

**Shayan** ([@Shayan-hab](https://github.com/Shayan-hab))
