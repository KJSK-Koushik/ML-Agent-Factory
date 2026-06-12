from __future__ import annotations

from functools import lru_cache

from ml_factory.common.config import get_settings
from ml_factory.llm.base import (
    LLMError,
    LLMMessage,
    LLMPermanentError,
    LLMRetryableError,
    LLMStreamInterruptedError,
    LLMUnavailableError,
)
from ml_factory.llm.chain import CircuitBreaker, FallbackChain
from ml_factory.llm.openrouter import OpenRouterClient

__all__ = [
    "CircuitBreaker",
    "FallbackChain",
    "LLMError",
    "LLMMessage",
    "LLMPermanentError",
    "LLMRetryableError",
    "LLMStreamInterruptedError",
    "LLMUnavailableError",
    "OpenRouterClient",
    "get_chat_llm",
]


@lru_cache(maxsize=1)
def get_chat_llm() -> FallbackChain | None:
    """Shared fallback chain built from settings, or None when no key is configured."""
    settings = get_settings()
    if not settings.openrouter_api_key:
        return None
    client = OpenRouterClient(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    return FallbackChain(client, settings.openrouter_model_chain, retries_per_model=settings.llm_retries_per_model)
