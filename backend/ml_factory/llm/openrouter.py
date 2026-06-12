from __future__ import annotations

import json
from typing import Any, AsyncGenerator, Callable

import httpx

from ml_factory.llm.base import LLMMessage, LLMPermanentError, LLMRetryableError

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

UsageHook = Callable[[str, dict[str, Any]], None]


class OpenRouterClient:
    """Streaming client for OpenRouter's OpenAI-compatible /chat/completions API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_seconds: float = 90.0,
        connect_timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        usage_hook: UsageHook | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = httpx.Timeout(timeout_seconds, connect=connect_timeout_seconds)
        self._transport = transport
        self.usage_hook = usage_hook

    def _report_usage(self, model: str, usage: dict[str, Any] | None) -> None:
        if usage and self.usage_hook is not None:
            try:
                self.usage_hook(model, usage)
            except Exception:
                pass  # usage accounting must never break a response

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": "ML Agent Factory",
        }

    def _body(
        self,
        model: str,
        messages: list[LLMMessage],
        system: str | None,
        max_tokens: int,
        temperature: float,
        stream: bool,
    ) -> dict[str, Any]:
        payload: list[dict[str, str]] = []
        if system:
            payload.append({"role": "system", "content": system})
        payload.extend({"role": item["role"], "content": item["content"]} for item in messages)
        return {
            "model": model,
            "messages": payload,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
            "usage": {"include": True},
        }

    @staticmethod
    def _raise_for_status(status_code: int, detail: str) -> None:
        if status_code in RETRYABLE_STATUS:
            raise LLMRetryableError(f"HTTP {status_code}: {detail[:300]}")
        raise LLMPermanentError(f"HTTP {status_code}: {detail[:300]}")

    async def stream_chat(
        self,
        model: str,
        messages: list[LLMMessage],
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> AsyncGenerator[str, None]:
        body = self._body(model, messages, system, max_tokens, temperature, stream=True)
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
                async with client.stream("POST", f"{self.base_url}/chat/completions", headers=self._headers(), json=body) as response:
                    if response.status_code != 200:
                        detail = (await response.aread()).decode("utf-8", errors="replace")
                        self._raise_for_status(response.status_code, detail)
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        raw = line[len("data: "):].strip()
                        if raw == "[DONE]":
                            return
                        try:
                            event = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        # OpenRouter reports mid-stream provider failures as error events.
                        if event.get("error"):
                            raise LLMRetryableError(str(event["error"])[:300])
                        self._report_usage(model, event.get("usage"))
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        text = (choices[0].get("delta") or {}).get("content")
                        if text:
                            yield text
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise LLMRetryableError(f"network error: {exc}") from exc

    async def complete(
        self,
        model: str,
        messages: list[LLMMessage],
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        body = self._body(model, messages, system, max_tokens, temperature, stream=False)
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
                response = await client.post(f"{self.base_url}/chat/completions", headers=self._headers(), json=body)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise LLMRetryableError(f"network error: {exc}") from exc
        if response.status_code != 200:
            self._raise_for_status(response.status_code, response.text)
        data = response.json()
        if data.get("error"):
            raise LLMRetryableError(str(data["error"])[:300])
        self._report_usage(model, data.get("usage"))
        choices = data.get("choices") or []
        if not choices:
            raise LLMRetryableError("response contained no choices")
        return str((choices[0].get("message") or {}).get("content") or "")
