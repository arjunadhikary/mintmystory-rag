from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Primary LLM
    llm_provider: Literal["gemini", "openai_compatible"] = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_api_key: str = ""
    llm_base_url: str = ""

    # Fallback LLM (used automatically when primary LLM fails, e.g. Gemini 429 -> Groq)
    fallback_llm_provider: Literal["gemini", "openai_compatible"] = "openai_compatible"
    fallback_llm_model: str = "qwen/qwen3.8-27b"
    fallback_llm_api_key: str = ""
    fallback_llm_base_url: str = "https://api.groq.com/openai/v1"

    # Cross-family Judge LLM (evaluation)
    judge_llm_provider: Literal["gemini", "openai_compatible"] = "openai_compatible"
    judge_llm_model: str = "qwen/qwen3.8-27b"
    judge_llm_api_key: str = ""
    judge_llm_base_url: str = "https://api.groq.com/openai/v1"

    # Embeddings & reranker
    embedding_provider: Literal["gemini", "local"] = "gemini"
    gemini_embed_api_key: str = ""
    gemini_embed_model: str = "gemini-embedding-001"
    gemini_embed_dim: int = 768
    local_embed_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rrf_k: int = 60
    ask_min_dense_score: float = 0.55
    ask_cache_ttl_seconds: int = 3600
    ask_cache_max_entries: int = 256

    # Storage & sync
    sqlite_db_path: Path = Path("data/knowledge_index.db")
    site_base_url: str = "https://mintmystory.com"
    site_web_src_dir: Path = Path("../apps/web/src")
    database_url: str = ""
    sync_api_key: str = ""

    # Token pricing (USD per 1M tokens)
    llm_input_cost_per_1m: float = 0.10
    llm_output_cost_per_1m: float = 0.40

    # Optional Langfuse tracing (no-op unless both keys are set)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"


def get_settings() -> Settings:
    return Settings()
