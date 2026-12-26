"""Application settings loaded from environment variables."""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, model_validator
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
    api_port: int = Field(
        default=8000,
        validation_alias=AliasChoices("api_port", "API_PORT", "PORT"),
    )

    database_url: str = Field(
        default="postgresql+psycopg://rights:change-me@localhost:5432/rights_rag",
        description="SQLAlchemy URL for PostgreSQL with pgvector.",
    )
    sources_path: Path = Field(default_factory=lambda: _repo_root() / "data/sources/sources.yml")
    raw_data_path: Path = Field(default_factory=lambda: _repo_root() / "data/raw")

    cellar_user_agent: str = "rights-rag/0.1 (legal research ingestion; +https://github.com/b0zhkov/user-rights-rag-system)"
    cellar_timeout_seconds: float = 60.0
    cellar_max_retries: int = 4
    cellar_request_pause_seconds: float = 0.4

    embedding_model: str = "BAAI/bge-m3"
    embedding_dimensions: int = 1024
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    embedding_provider: str = "hash"
    reranker_provider: str = "lexical"
    allow_real_models: bool = False
    retrieval_index_path: Path | None = None
    retrieval_jsonl_path: Path | None = None

    llm_api_key: str = ""
    llm_api_base: str = ""
    llm_model: str = ""
    llm_timeout_seconds: float = 45.0
    ask_retrieval_mode: str = "hybrid_rrf"
    ask_top_k: int = 8
    ask_min_retrieval_score: float = 0.01

    @model_validator(mode="after")
    def prefer_paas_port(self) -> "Settings":
        """PaaS hosts inject PORT; it must override the local API_PORT default."""

        raw = os.environ.get("PORT")
        if raw:
            self.api_port = int(raw)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
