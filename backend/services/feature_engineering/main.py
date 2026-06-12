from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from ml_factory.agents.feature_engineering import FeatureEngineeringAgent
from ml_factory.common.logging import configure_logging
from ml_factory.common.schemas import ProblemType, ServiceHealth

logger = configure_logging("feature_engineering")
app = FastAPI(title="ML Factory Feature Engineering Agent")


class EngineerRequest(BaseModel):
    run_id: str
    processed_path: Path
    problem_type: ProblemType
    target_column: str | None = None


@app.get("/health", response_model=ServiceHealth)
async def health() -> ServiceHealth:
    return ServiceHealth(service="feature_engineering")


@app.post("/engineer")
async def engineer(request: EngineerRequest) -> dict:
    return FeatureEngineeringAgent().engineer(
        request.run_id,
        request.processed_path,
        request.problem_type,
        request.target_column,
    ).model_dump(mode="json")

