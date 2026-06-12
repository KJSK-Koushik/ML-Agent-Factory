from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from ml_factory.agents.unsupervised_training import UnsupervisedTrainingAgent
from ml_factory.common.logging import configure_logging
from ml_factory.common.schemas import ServiceHealth

logger = configure_logging("unsupervised_training")
app = FastAPI(title="ML Factory Unsupervised Training Agent")


class TrainRequest(BaseModel):
    run_id: str
    features_path: Path
    metadata_path: Path
    dataset_hash: str
    quality_report: dict[str, Any]


@app.get("/health", response_model=ServiceHealth)
async def health() -> ServiceHealth:
    return ServiceHealth(service="unsupervised_training")


@app.post("/train")
async def train(request: TrainRequest) -> dict:
    return UnsupervisedTrainingAgent().train(**request.model_dump()).model_dump(mode="json")

