from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AgentState(str, Enum):
    idle = "IDLE"
    planning = "PLANNING"
    executing_tool = "EXECUTING_TOOL"
    awaiting_peer_review = "AWAITING_PEER_REVIEW"
    retrying = "RETRYING"
    success = "SUCCESS"
    failed = "FAILED"


class EventKind(str, Enum):
    state_change = "state_change"
    activity = "activity"
    iac_request = "iac_request"
    iac_response = "iac_response"
    iac_error = "iac_error"
    llm_usage = "llm_usage"
    error = "error"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class TelemetryEvent(BaseModel):
    """One observable fact about the factory: a state transition, a sub-task
    activity, one leg of an inter-agent call, or an LLM usage record."""

    id: int | None = None
    run_id: str = ""
    agent: str
    kind: EventKind
    state: AgentState | None = None
    activity: str | None = None
    correlation_id: str | None = None
    timestamp: str = Field(default_factory=utc_now_iso)
    payload: dict[str, Any] = Field(default_factory=dict)
