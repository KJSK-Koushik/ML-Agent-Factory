from __future__ import annotations

from fastapi import FastAPI

from ml_factory.agents.evaluation import EvaluationAgent
from ml_factory.common.logging import configure_logging
from ml_factory.common.schemas import EvaluationRequest, ServiceHealth

logger = configure_logging("evaluation")
app = FastAPI(title="ML Factory Evaluation Agent")


@app.get("/health", response_model=ServiceHealth)
async def health() -> ServiceHealth:
    return ServiceHealth(service="evaluation")


@app.post("/evaluate")
async def evaluate(request: EvaluationRequest) -> dict:
    return EvaluationAgent().evaluate(request).model_dump(mode="json")

