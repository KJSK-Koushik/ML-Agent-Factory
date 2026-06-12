from __future__ import annotations

from fastapi import FastAPI

from ml_factory.agents.data_processing import DataProcessingAgent
from ml_factory.common.logging import configure_logging
from ml_factory.common.schemas import PipelineRequest, ServiceHealth

logger = configure_logging("data_processing")
app = FastAPI(title="ML Factory Data Processing Agent")


@app.get("/health", response_model=ServiceHealth)
async def health() -> ServiceHealth:
    return ServiceHealth(service="data_processing")


@app.post("/process")
async def process(request: PipelineRequest) -> dict:
    return DataProcessingAgent().process(request).model_dump(mode="json")

