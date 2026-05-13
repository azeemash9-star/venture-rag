"""Application settings loaded from environment variables (or `.env` in dev)."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration. No secrets — only infrastructure values."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Ollama (host:port, full URL with scheme)
    ollama_host: str = "http://host.docker.internal:11434"
    chat_model: str = "llama3.2:3b"
    embed_model: str = "nomic-embed-text"

    # Qdrant
    qdrant_host: str = "qdrant"
    qdrant_port: int = 6333

    # Retrieval
    retrieval_k: int = 4
    retrieval_score_threshold: float = 0.35

    # Chunking
    chunk_size_tokens: int = 450
    chunk_overlap_tokens: int = 80

    # Generation
    chat_max_tokens: int = 512
    summary_max_tokens: int = 250
    history_window: int = 4  # last N messages kept in chat prompt

    # Timeouts (seconds)
    ollama_timeout_s: float = 60.0
    embed_timeout_s: float = 10.0
    wiki_timeout_s: float = 10.0

    # Retries
    ollama_retries: int = 2
    wiki_retries: int = 1

    # Logging
    log_level: str = "INFO"


def get_settings() -> Settings:
    """Single source of truth — instantiated once per process via FastAPI lifespan."""
    return Settings()
