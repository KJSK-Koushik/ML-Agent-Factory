from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from ml_factory.agents.nlp import NLPAgent
from ml_factory.common.logging import configure_logging
from ml_factory.common.schemas import ProblemType, ServiceHealth

logger = configure_logging("nlp")
app = FastAPI(title="ML Factory NLP Agent")


class NLPTrainRequest(BaseModel):
    run_id: str
    processed_path: Path
    text_column: str | None = None
    target_column: str | None = None
    problem_type: ProblemType
    dataset_hash: str
    quality_report: dict[str, Any]


@app.get("/health", response_model=ServiceHealth)
async def health() -> ServiceHealth:
    return ServiceHealth(service="nlp")


@app.post("/train")
async def train(request: NLPTrainRequest) -> dict:
    return NLPAgent().train(**request.model_dump()).model_dump(mode="json")

