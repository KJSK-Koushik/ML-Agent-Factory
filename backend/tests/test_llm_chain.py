from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from ml_factory.llm.base import LLMPermanentError, LLMUnavailableError
from ml_factory.llm.chain import CircuitBreaker, FallbackChain
from ml_factory.llm.openrouter import OpenRouterClient


def sse_body(*chunks: str) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': chunk}}]})}\n\n" for chunk in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def make_client(handler) -> OpenRouterClient:
    return OpenRouterClient(api_key="test-key", transport=httpx.MockTransport(handler))


def make_chain(handler, models: list[str], **kwargs) -> FallbackChain:
    kwargs.setdefault("backoff_base_seconds", 0.0)
    return FallbackChain(make_client(handler), models, **kwargs)


async def collect(chain: FallbackChain, message: str = "hi") -> str:
    parts = []
    async for chunk in chain.stream_chat([{"role": "user", "content": message}]):
        parts.append(chunk)
    return "".join(parts)


def test_stream_parses_sse_chunks():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body("Hel", "lo"))

    chain = make_chain(handler, ["model-a"])
    assert asyncio.run(collect(chain)) == "Hello"


def test_fallback_to_second_model_on_rate_limit():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "model-a":
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        return httpx.Response(200, content=sse_body("from-b"))

    chain = make_chain(handler, ["model-a", "model-b"], retries_per_model=2)
    assert asyncio.run(collect(chain)) == "from-b"
    assert calls == ["model-a", "model-a", "model-b"]  # retried primary, then fell back


def test_permanent_error_skips_retries():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "model-a":
            return httpx.Response(400, json={"error": {"message": "bad request"}})
        return httpx.Response(200, content=sse_body("ok"))

    chain = make_chain(handler, ["model-a", "model-b"], retries_per_model=3)
    assert asyncio.run(collect(chain)) == "ok"
    assert calls == ["model-a", "model-b"]  # no retry burn on a 400


def test_all_models_failing_raises_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "down"}})

    chain = make_chain(handler, ["model-a", "model-b"], retries_per_model=1)
    with pytest.raises(LLMUnavailableError):
        asyncio.run(collect(chain))


def test_circuit_breaker_opens_and_recovers():
    breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=9999.0)
    breaker.record_failure("m")
    assert breaker.available("m")
    breaker.record_failure("m")
    assert not breaker.available("m")
    breaker.record_success("m")
    assert breaker.available("m")


def test_complete_returns_text():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "42"}}]})

    chain = make_chain(handler, ["model-a"])
    result = asyncio.run(chain.complete([{"role": "user", "content": "answer?"}]))
    assert result == "42"


def test_system_prompt_is_first_message():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=sse_body("ok"))

    chain = make_chain(handler, ["model-a"])

    async def run():
        async for _ in chain.stream_chat([{"role": "user", "content": "q"}], system="SYS"):
            pass

    asyncio.run(run())
    assert seen["messages"][0] == {"role": "system", "content": "SYS"}
    assert seen["messages"][1]["role"] == "user"
