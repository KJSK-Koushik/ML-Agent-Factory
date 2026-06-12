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


def _telemetry_usage_hook(model: str, usage: dict) -> None:
    from ml_factory.observability import EventKind, get_telemetry

    get_telemetry().emit(
        "chatbot",
        EventKind.llm_usage,
        payload={
            "model": model,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "cost": usage.get("cost"),
        },
    )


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
        usage_hook=_telemetry_usage_hook,
    )
    return FallbackChain(client, settings.openrouter_model_chain, retries_per_model=settings.llm_retries_per_model)
