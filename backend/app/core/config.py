"""Application settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "InsiderSentinel-AI"
    app_env: str = "development"
    data_mode: str = "synthetic"
    log_level: str = "INFO"
    secret_key: str = "change-me-to-a-long-random-secret-key"
    access_token_expire_minutes: int = 60

    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "ueba"
    postgres_password: str = "ueba_secure_password"
    postgres_db: str = "insider_sentinel"
    database_url: str | None = None

    elasticsearch_url: str = "http://localhost:9200"
    elasticsearch_index_prefix: str = "ueba"

    redis_enabled: bool = False
    flink_simulation_mode: bool = True

    ml_checkpoint_dir: str = "ml/checkpoints"
    ml_device: str = "cpu"
    ml_anomaly_threshold: float = 0.75
    ml_risk_low: float = 0.40
    ml_risk_medium: float = 0.60
    ml_risk_high: float = 0.80
    ml_risk_critical: float = 0.92

    admin_username: str = "analyst"
    admin_password: str = "replace-me"
    admin_email: str = "analyst@example.com"

    # SQLite fallback for local demos; set false in Docker with Postgres
    use_memory_store: bool = True

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
