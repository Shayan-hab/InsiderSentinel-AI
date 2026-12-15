# Data Pipeline

## Unified event schema

All sources map into `UnifiedEvent` (`ml/data/ingestion/schema.py`).

## CERT integration

1. Download manually from KiltHub (license/access required).
2. `python scripts/download_dataset.py --archive path/to/cert.zip`
3. `python scripts/inspect_dataset.py`
4. Adapter maps `logon.csv`, `device.csv`, `file.csv`, `email.csv`, optional `http.csv`.

Unsupported/version-specific fields are preserved in `metadata` — never invented.

## Synthetic demonstration mode

```bash
python scripts/generate_synthetic_data.py --employees 50 --days 30
```

Produces normal baselines plus correlated anomalous scenarios (`data_exfil`, `credential_abuse`, `sabotage`). Synthetic results must not be presented as real-world detection performance.

## Feature engineering

`BehavioralFeatureEngineer` builds employee × time-window vectors covering authentication, file, USB, email, developer, and cross-domain signals. Personal baselines use only prior windows (no leakage).

## Streaming

- Real PyFlink job: `streaming/flink/jobs/behavioral_window_job.py`
- Local default: `python -m streaming.simulation.batch_simulator`
- Both use `streaming/flink/operators/aggregations.py`
