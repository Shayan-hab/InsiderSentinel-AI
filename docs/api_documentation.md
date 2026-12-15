# API Documentation

Interactive OpenAPI docs: `http://localhost:8000/docs`

## Auth

- `POST /api/auth/login` (form: username/password) → JWT
- `GET /api/auth/me`
- `POST /api/auth/logout`

Default demo user: `analyst` / `changeme`

## Core endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/dashboard/overview` | SOC KPIs |
| GET | `/api/employees` | Employee table |
| GET | `/api/employees/{id}` | Profile |
| GET | `/api/alerts` | Alert list/filter |
| GET | `/api/alerts/{id}` | Investigation payload |
| PATCH | `/api/alerts/{id}/status` | Status workflow |
| POST | `/api/investigations` | Open investigation |
| GET | `/api/ml/performance` | Real metrics or empty state |
| POST | `/api/ml/train` | Retrain (admin/analyst) |
| POST | `/api/events/ingest` | Validate + ingest events |
| GET | `/api/system/health` | Public health |
| WS | `/ws/alerts` | Live alert snapshot/heartbeat |

All sensitive routes require `Authorization: Bearer <token>`.
