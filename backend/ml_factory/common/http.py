from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

import httpx


def _payload_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Compact, log-safe description of an inter-agent payload."""
    summary: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            text = str(value)
            summary[key] = text if len(text) <= 120 else text[:117] + "..."
        elif isinstance(value, dict):
            summary[key] = f"<dict:{len(value)} keys>"
        elif isinstance(value, list):
            summary[key] = f"<list:{len(value)} items>"
        else:
            summary[key] = f"<{type(value).__name__}>"
    return summary


class AsyncRetryClient:
    """httpx wrapper with exponential backoff for inter-agent calls.

    When constructed with `source`, every call emits inter-agent-communication
    (IAC) telemetry spans: request, response, and per-attempt errors, all joined
    by a correlation id."""

    def __init__(
        self,
        timeout: float = 180.0,
        retries: int = 3,
        backoff_seconds: float = 0.4,
        source: str | None = None,
    ) -> None:
        self.timeout = timeout
        self.retries = retries
        self.backoff_seconds = backoff_seconds
        self.source = source
        self._agent_by_url: dict[str, str] | None = None

    def _target_agent(self, url: str) -> str:
        if self._agent_by_url is None:
            from ml_factory.common.config import get_settings

            settings = get_settings()
            self._agent_by_url = {
                settings.orchestrator_url: "orchestrator",
                settings.data_processing_url: "data_processing",
                settings.feature_engineering_url: "feature_engineering",
                settings.supervised_training_url: "supervised_training",
                settings.unsupervised_training_url: "unsupervised_training",
                settings.evaluation_url: "evaluation",
                settings.nlp_url: "nlp",
            }
        for base, agent in self._agent_by_url.items():
            if url.startswith(base):
                return agent
        return url

    def _emit(self, kind_name: str, correlation_id: str, run_id: str, payload: dict[str, Any]) -> None:
        if not self.source:
            return
        try:
            from ml_factory.observability import EventKind, get_telemetry

            get_telemetry().emit(
                self.source,
                EventKind(kind_name),
                run_id=run_id,
                correlation_id=correlation_id,
                payload=payload,
            )
        except Exception:
            pass  # telemetry must never break inter-agent calls

    async def post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        correlation_id = uuid.uuid4().hex[:12]
        run_id = str(payload.get("run_id", ""))
        target = self._target_agent(url)
        self._emit(
            "iac_request",
            correlation_id,
            run_id,
            {"from": self.source, "to": target, "url": url, "method": "POST", "payload_summary": _payload_summary(payload)},
        )
        started = time.monotonic()
        last_error: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(self.retries):
                try:
                    response = await client.post(url, json=payload)
                    response.raise_for_status()
                    body = response.json()
                    self._emit(
                        "iac_response",
                        correlation_id,
                        run_id,
                        {
                            "from": target,
                            "to": self.source,
                            "url": url,
                            "status": response.status_code,
                            "duration_ms": round((time.monotonic() - started) * 1000, 1),
                            "attempts": attempt + 1,
                            "response_bytes": len(response.content),
                        },
                    )
                    return body
                except (httpx.HTTPError, ValueError) as exc:
                    last_error = exc
                    self._emit(
                        "iac_error",
                        correlation_id,
                        run_id,
                        {"from": self.source, "to": target, "url": url, "attempt": attempt + 1, "error": str(exc)[:300]},
                    )
                    if attempt == self.retries - 1:
                        break
                    await asyncio.sleep(self.backoff_seconds * (2**attempt))
        raise RuntimeError(f"POST {url} failed after {self.retries} attempts: {last_error}") from last_error

    async def get_json(self, url: str) -> dict[str, Any]:
        last_error: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(self.retries):
                try:
                    response = await client.get(url)
                    response.raise_for_status()
                    return response.json()
                except (httpx.HTTPError, ValueError) as exc:
                    last_error = exc
                    if attempt == self.retries - 1:
                        break
                    await asyncio.sleep(self.backoff_seconds * (2**attempt))
        raise RuntimeError(f"GET {url} failed after {self.retries} attempts: {last_error}") from last_error
