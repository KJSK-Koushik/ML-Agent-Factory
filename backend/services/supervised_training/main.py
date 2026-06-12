from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from ml_factory.agents.supervised_training import SupervisedTrainingAgent
from ml_factory.common.logging import configure_logging
from ml_factory.common.schemas import ProblemType, ServiceHealth

logger = configure_logging("supervised_training")
app = FastAPI(title="ML Factory Supervised Training Agent")


class TrainRequest(BaseModel):
    run_id: str
    features_path: Path
    target_path: Path
    metadata_path: Path
    problem_type: ProblemType
    dataset_hash: str
    target_column: str | None = None
    quality_report: dict[str, Any]
    feedback: dict[str, Any] = Field(default_factory=dict)


@app.get("/health", response_model=ServiceHealth)
async def health() -> ServiceHealth:
    return ServiceHealth(service="supervised_training")


@app.post("/train")
async def train(request: TrainRequest) -> dict:
    return SupervisedTrainingAgent().train(**request.model_dump()).model_dump(mode="json")
