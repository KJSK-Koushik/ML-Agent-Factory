from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import AsyncGenerator

from ml_factory.llm.base import (
    LLMMessage,
    LLMPermanentError,
    LLMRetryableError,
    LLMStreamInterruptedError,
    LLMUnavailableError,
)
from ml_factory.llm.openrouter import OpenRouterClient

logger = logging.getLogger("ml_factory.llm")


class CircuitBreaker:
    """Per-model breaker: after `failure_threshold` consecutive failures the model
    is skipped until `cooldown_seconds` elapses."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 120.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def available(self, model: str) -> bool:
        opened = self._opened_at.get(model)
        if opened is None:
            return True
        if time.monotonic() - opened >= self.cooldown_seconds:
            # Half-open: allow one probe attempt.
            del self._opened_at[model]
            self._failures[model] = self.failure_threshold - 1
            return True
        return False

    def record_success(self, model: str) -> None:
        self._failures.pop(model, None)
        self._opened_at.pop(model, None)

    def record_failure(self, model: str) -> None:
        count = self._failures.get(model, 0) + 1
        self._failures[model] = count
        if count >= self.failure_threshold:
            self._opened_at[model] = time.monotonic()
            logger.warning("circuit opened for model %s (%d consecutive failures)", model, count)


class FallbackChain:
    """Tries each model in order with retries + exponential backoff. A model that
    fails before yielding any text is replaced transparently by the next one; a
    failure after text was yielded raises LLMStreamInterruptedError so the caller
    can finish the answer deterministically instead of duplicating output."""

    def __init__(
        self,
        client: OpenRouterClient,
        models: list[str],
        retries_per_model: int = 2,
        backoff_base_seconds: float = 0.5,
        backoff_max_seconds: float = 8.0,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if not models:
            raise ValueError("FallbackChain requires at least one model")
        self.client = client
        self.models = models
        self.retries_per_model = max(1, retries_per_model)
        self.backoff_base_seconds = backoff_base_seconds
        self.backoff_max_seconds = backoff_max_seconds
        self.breaker = breaker or CircuitBreaker()

    async def _sleep_backoff(self, attempt: int) -> None:
        delay = min(self.backoff_max_seconds, self.backoff_base_seconds * (2**attempt))
        await asyncio.sleep(delay * (0.5 + random.random()))

    async def stream_chat(
        self,
        messages: list[LLMMessage],
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> AsyncGenerator[str, None]:
        last_error: Exception | None = None
        for model in self.models:
            if not self.breaker.available(model):
                continue
            for attempt in range(self.retries_per_model):
                yielded = False
                try:
                    async for chunk in self.client.stream_chat(model, messages, system, max_tokens, temperature):
                        yielded = True
                        yield chunk
                    self.breaker.record_success(model)
                    return
                except LLMPermanentError as exc:
                    last_error = exc
                    self.breaker.record_failure(model)
                    logger.warning("model %s permanent error, moving to next model: %s", model, exc)
                    break
                except LLMRetryableError as exc:
                    last_error = exc
                    self.breaker.record_failure(model)
                    if yielded:
                        raise LLMStreamInterruptedError(f"{model} failed mid-stream: {exc}") from exc
                    logger.warning("model %s attempt %d failed: %s", model, attempt + 1, exc)
                    if attempt < self.retries_per_model - 1:
                        await self._sleep_backoff(attempt)
        raise LLMUnavailableError(f"all models failed; last error: {last_error}")

    async def complete(
        self,
        messages: list[LLMMessage],
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        last_error: Exception | None = None
        for model in self.models:
            if not self.breaker.available(model):
                continue
            for attempt in range(self.retries_per_model):
                try:
                    result = await self.client.complete(model, messages, system, max_tokens, temperature)
                    self.breaker.record_success(model)
                    return result
                except LLMPermanentError as exc:
                    last_error = exc
                    self.breaker.record_failure(model)
                    logger.warning("model %s permanent error, moving to next model: %s", model, exc)
                    break
                except LLMRetryableError as exc:
                    last_error = exc
                    self.breaker.record_failure(model)
                    logger.warning("model %s attempt %d failed: %s", model, attempt + 1, exc)
                    if attempt < self.retries_per_model - 1:
                        await self._sleep_backoff(attempt)
        raise LLMUnavailableError(f"all models failed; last error: {last_error}")
