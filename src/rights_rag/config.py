"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration. Secrets come from the environment, never from code."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "rights-rag"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    database_url: str = Field(
        default="postgresql+psycopg://rights:change-me@localhost:5432/rights_rag",
        description="SQLAlchemy URL for PostgreSQL with pgvector.",
    )
    sources_path: Path = Field(default_factory=lambda: _repo_root() / "data/sources/sources.yml")

    embedding_model: str = "BAAI/bge-m3"
    embedding_dimensions: int = 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
