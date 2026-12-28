"""Local LLM integration and TDL assistant engine for TIA Milestone 4."""

from llm.config import TIAConfig
from llm.ollama_client import (
    OllamaClient,
    OllamaClientConfig,
    OllamaConnectionError,
    OllamaGenerationError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
)

__all__ = [
    "OllamaClient",
    "OllamaClientConfig",
    "OllamaConnectionError",
    "OllamaGenerationError",
    "OllamaModelNotFoundError",
    "OllamaTimeoutError",
    "TIAConfig",
]
