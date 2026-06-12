from __future__ import annotations

import asyncio
from typing import Any

import httpx


class AsyncRetryClient:
    """Small httpx wrapper with exponential backoff for inter-agent calls."""

    def __init__(self, timeout: float = 180.0, retries: int = 3, backoff_seconds: float = 0.4) -> None:
        self.timeout = timeout
        self.retries = retries
        self.backoff_seconds = backoff_seconds

    async def post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(self.retries):
                try:
                    response = await client.post(url, json=payload)
                    response.raise_for_status()
                    return response.json()
                except (httpx.HTTPError, ValueError) as exc:
                    last_error = exc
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

