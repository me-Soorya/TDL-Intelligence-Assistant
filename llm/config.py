"""Centralized environment-driven configuration for TIA Milestone 4."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    return int(val) if val is not None and val.strip() else default


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    return float(val) if val is not None and val.strip() else default


@dataclass
class TIAConfig:
    """Configurable local settings for TIA retrieval, context, and Ollama LLM."""

    ollama_host: str = "http://localhost:11434"
    llm_model: str = "qwen2.5-coder:3b"
    embed_model: str = "nomic-embed-text"

    # Retrieval & RRF defaults
    vector_top_k: int = 15
    bm25_top_k: int = 15
    final_top_k: int = 6
    rrf_k: int = 60
    vector_weight: float = 1.0
    bm25_weight: float = 1.15
    include_manual_review: bool = True

    # Context expansion & token budgeting (conservative for 3B local model)
    expand_context: bool = True
    max_expanded_chunks: int = 4
    context_token_budget: int = 2400
    history_token_budget: int = 1200
    max_history_turns: int = 8

    # Generation parameters
    temperature: float = 0.2
    top_p: float = 0.9
    num_predict: int = 1024
    num_ctx: int = 8192
    request_timeout: float = 120.0
    stream: bool = True

    @classmethod
    def from_env(cls) -> TIAConfig:
        """Load configuration from TIA_* environment variables with safe defaults."""
        return cls(
            ollama_host=os.getenv("TIA_OLLAMA_HOST", "http://localhost:11434"),
            llm_model=os.getenv("TIA_LLM_MODEL", "qwen2.5-coder:3b"),
            embed_model=os.getenv("TIA_EMBED_MODEL", "nomic-embed-text"),
            vector_top_k=_env_int("TIA_VECTOR_TOP_K", 15),
            bm25_top_k=_env_int("TIA_BM25_TOP_K", 15),
            final_top_k=_env_int("TIA_FINAL_TOP_K", 6),
            rrf_k=_env_int("TIA_RRF_K", 60),
            vector_weight=_env_float("TIA_VECTOR_WEIGHT", 1.0),
            bm25_weight=_env_float("TIA_BM25_WEIGHT", 1.15),
            include_manual_review=_env_bool("TIA_INCLUDE_MANUAL_REVIEW", True),
            expand_context=_env_bool("TIA_EXPAND_CONTEXT", True),
            max_expanded_chunks=_env_int("TIA_MAX_EXPANDED_CHUNKS", 4),
            context_token_budget=_env_int("TIA_CONTEXT_TOKEN_BUDGET", 2400),
            history_token_budget=_env_int("TIA_HISTORY_TOKEN_BUDGET", 1200),
            max_history_turns=_env_int("TIA_MAX_HISTORY_TURNS", 8),
            temperature=_env_float("TIA_TEMPERATURE", 0.2),
            top_p=_env_float("TIA_TOP_P", 0.9),
            num_predict=_env_int("TIA_NUM_PREDICT", 1024),
            num_ctx=_env_int("TIA_NUM_CTX", 8192),
            request_timeout=_env_float("TIA_REQUEST_TIMEOUT", 120.0),
            stream=_env_bool("TIA_STREAMING", True),
        )
