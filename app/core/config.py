"""
Application configuration via pydantic-settings.
Reads from .env file and environment variables.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the Adaptive Quiz Generator backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────
    GEMINI_API_KEY: str
    GEMINI_MODEL: str = "gemini-3-flash-preview"

    # ── Embeddings ───────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # ── ChromaDB ─────────────────────────────────────────────────────────
    CHROMA_PERSIST_DIR: str = "./chroma_data"

    # ── Chunking ─────────────────────────────────────────────────────────
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64

    # ── Hybrid Search Weights ────────────────────────────────────────────
    BM25_WEIGHT: float = 0.4
    VECTOR_WEIGHT: float = 0.6

    # ── MMR Parameters ───────────────────────────────────────────────────
    MMR_LAMBDA: float = 0.7
    MMR_TOP_K: int = 5
    MMR_FETCH_K: int = 20


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton of the application settings."""
    return Settings()  # type: ignore[call-arg]
