from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EvalDimension(str, Enum):
    task_completion = "task_completion"
    execution_accuracy = "execution_accuracy"
    semantic_alignment = "semantic_alignment"
    latency = "latency"
    cost_efficiency = "cost_efficiency"


# Relative importance of each dimension in the composite score. When a dimension
# could not be measured (e.g. no judge available), the remaining weights are
# renormalized so the composite stays comparable.
DEFAULT_WEIGHTS: dict[EvalDimension, float] = {
    EvalDimension.task_completion: 0.35,
    EvalDimension.execution_accuracy: 0.20,
    EvalDimension.semantic_alignment: 0.25,
    EvalDimension.latency: 0.10,
    EvalDimension.cost_efficiency: 0.10,
}


class EvalRecord(BaseModel):
    """One quality assessment of a pipeline run or a chat turn, on a 0-1 scale."""

    id: int | None = None
    run_id: str
    subject: str  # "pipeline_run" | "chat_turn"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
    scores: dict[str, float] = Field(default_factory=dict)
    composite: float = 0.0
    grade: str = ""
    judge_model: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


def composite_score(scores: dict[str, float], weights: dict[EvalDimension, float] | None = None) -> float:
    weights = weights or DEFAULT_WEIGHTS
    total_weight = 0.0
    total = 0.0
    for dimension, weight in weights.items():
        value = scores.get(dimension.value)
        if value is None:
            continue
        total += max(0.0, min(1.0, float(value))) * weight
        total_weight += weight
    return round(total / total_weight, 4) if total_weight > 0 else 0.0


def grade_for(composite: float) -> str:
    if composite >= 0.90:
        return "excellent"
    if composite >= 0.75:
        return "good"
    if composite >= 0.55:
        return "acceptable"
    return "needs_attention"
