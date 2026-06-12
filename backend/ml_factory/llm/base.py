from __future__ import annotations

from typing import TypedDict


class LLMMessage(TypedDict):
    role: str
    content: str


class LLMError(Exception):
    """Base error for the LLM provider layer."""


class LLMRetryableError(LLMError):
    """Transient failure (rate limit, timeout, 5xx, network). Safe to retry."""


class LLMPermanentError(LLMError):
    """Non-retryable failure (bad request, auth, unknown model). Skip to the next model."""


class LLMStreamInterruptedError(LLMError):
    """The stream died after text was already yielded. Retrying would duplicate output."""


class LLMUnavailableError(LLMError):
    """Every model in the fallback chain failed."""
