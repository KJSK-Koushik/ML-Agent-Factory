from __future__ import annotations

from datetime import datetime
from typing import Any

from ml_factory.observability import EventKind, TelemetryEvent

# Latency budget per run: full score up to the soft budget, linear decay to the
# hard cap. Tuned for small/medium CSV datasets on a single machine.
LATENCY_SOFT_SECONDS = 120.0
LATENCY_HARD_SECONDS = 900.0

# Token budget per assessed interaction for cost efficiency on free-tier models.
TOKEN_SOFT_BUDGET = 4000
TOKEN_HARD_BUDGET = 32000


def task_completion_score(verdict: str | None) -> float:
    if verdict == "pass":
        return 1.0
    if verdict == "fail":
        # A model was produced but did not meet quality thresholds after rework.
        return 0.4
    return 0.0


def execution_accuracy_score(events: list[TelemetryEvent]) -> tuple[float, dict[str, Any]]:
    """How cleanly did the agents execute: failed inter-agent calls and rework
    retries both count against accuracy."""
    requests = sum(1 for event in events if event.kind == EventKind.iac_request)
    errors = sum(1 for event in events if event.kind == EventKind.iac_error)
    retries = sum(1 for event in events if event.state is not None and event.state.value == "RETRYING")
    failed_states = sum(1 for event in events if event.state is not None and event.state.value == "FAILED")
    score = 1.0
    if requests > 0:
        score -= 0.5 * (errors / requests)
    score -= 0.15 * retries
    score -= 0.30 * failed_states
    details = {"iac_requests": requests, "iac_errors": errors, "rework_retries": retries, "failed_states": failed_states}
    return max(0.0, round(score, 4)), details


def latency_score(events: list[TelemetryEvent]) -> tuple[float | None, dict[str, Any]]:
    timestamps = [event.timestamp for event in events if event.timestamp]
    if len(timestamps) < 2:
        return None, {}
    try:
        start = datetime.fromisoformat(timestamps[0])
        end = datetime.fromisoformat(timestamps[-1])
    except ValueError:
        return None, {}
    elapsed = max(0.0, (end - start).total_seconds())
    if elapsed <= LATENCY_SOFT_SECONDS:
        score = 1.0
    elif elapsed >= LATENCY_HARD_SECONDS:
        score = 0.0
    else:
        score = 1.0 - (elapsed - LATENCY_SOFT_SECONDS) / (LATENCY_HARD_SECONDS - LATENCY_SOFT_SECONDS)
    return round(score, 4), {"elapsed_seconds": round(elapsed, 1)}


def cost_efficiency_score(events: list[TelemetryEvent]) -> tuple[float, dict[str, Any]]:
    total_tokens = 0
    total_cost = 0.0
    for event in events:
        if event.kind != EventKind.llm_usage:
            continue
        total_tokens += int(event.payload.get("total_tokens") or 0)
        total_cost += float(event.payload.get("cost") or 0.0)
    if total_tokens <= TOKEN_SOFT_BUDGET:
        score = 1.0
    elif total_tokens >= TOKEN_HARD_BUDGET:
        score = 0.1
    else:
        score = 1.0 - 0.9 * (total_tokens - TOKEN_SOFT_BUDGET) / (TOKEN_HARD_BUDGET - TOKEN_SOFT_BUDGET)
    return round(score, 4), {"total_tokens": total_tokens, "total_cost_usd": round(total_cost, 6)}
