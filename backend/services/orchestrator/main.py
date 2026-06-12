from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from ml_factory.agents.chatbot import ArtifactChatbot
from ml_factory.agents.drift import DriftMonitor
from ml_factory.common.artifacts import ArtifactStore
from ml_factory.common.config import get_settings
from ml_factory.common.logging import configure_logging
from ml_factory.common.registry import ExperimentRegistry
from ml_factory.common.schemas import ChatRequest, ChatTurnEvalRequest, PredictRequest, ServiceHealth
from ml_factory.evaluation import AgentEvaluator
from ml_factory.observability import get_telemetry
from ml_factory.orchestration.runtime import ActiveRunRegistry, EventBus, PipelineOrchestrator

logger = configure_logging("orchestrator")
app = FastAPI(title="ML Factory Orchestrator")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup() -> None:
    settings = get_settings()
    app.state.event_bus = EventBus()
    app.state.store = ArtifactStore(settings.artifacts_dir)
    app.state.registry = ExperimentRegistry(settings.registry_path)
    app.state.orchestrator = PipelineOrchestrator(event_bus=app.state.event_bus, store=app.state.store, registry=app.state.registry)
    app.state.chatbot = ArtifactChatbot(store=app.state.store, registry=app.state.registry)
    app.state.evaluator = AgentEvaluator()
    app.state.active_runs = ActiveRunRegistry()
    get_telemetry().bind_loop()


@app.get("/health", response_model=ServiceHealth)
async def health() -> ServiceHealth:
    return ServiceHealth(service="orchestrator")


@app.post("/runs")
async def create_run(
    background_tasks: BackgroundTasks,
    problem_statement: str = Form(...),
    target_column: str | None = Form(None),
    files: list[UploadFile] = File(...),
) -> dict[str, str]:
    orchestrator: PipelineOrchestrator = app.state.orchestrator
    store: ArtifactStore = app.state.store
    active_runs: ActiveRunRegistry = app.state.active_runs

    fingerprint = ActiveRunRegistry.fingerprint(problem_statement, target_column, [(upload.filename or "", upload.file) for upload in files])
    existing = active_runs.lookup(fingerprint)
    if existing:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "duplicate_run",
                "run_id": existing.run_id,
                "status": "in_progress",
                "message": (
                    f"This exact pipeline is already in progress as run {existing.run_id[:12]} "
                    f"(started {int(existing.elapsed_seconds)}s ago). It was not restarted - follow the existing run instead."
                ),
            },
        )

    run_id = orchestrator.new_run_id()
    active_runs.register(fingerprint, run_id)  # claim the slot before any await so a racing duplicate sees it
    try:
        run_dir = store.run_dir(run_id)
        saved_paths: list[Path] = []
        for upload in files:
            destination = run_dir / upload.filename
            with destination.open("wb") as handle:
                shutil.copyfileobj(upload.file, handle)
            saved_paths.append(destination)
        dataset_path = await orchestrator.save_uploads(run_id, saved_paths)
    except Exception:
        active_runs.release(run_id)
        raise

    async def run_then_evaluate() -> None:
        try:
            result = await orchestrator.run(run_id, dataset_path, problem_statement, target_column)
        finally:
            active_runs.release(run_id)
        try:
            await app.state.evaluator.evaluate_run(
                run_id,
                problem_statement,
                result.verdict.value,
                result.message,
                metrics=result.metrics,
                problem_type=result.problem_type.value,
            )
        except Exception:
            logger.exception("post-run evaluation failed for %s", run_id)

    background_tasks.add_task(run_then_evaluate)
    return {"run_id": run_id, "status": "started"}


@app.get("/runs/{run_id}/events")
async def events(run_id: str) -> StreamingResponse:
    bus: EventBus = app.state.event_bus

    async def generator():
        queue = bus.queue(run_id)
        while True:
            event = await queue.get()
            yield f"event: {event.event_type}\ndata: {event.model_dump_json()}\n\n"
            if event.event_type == "verdict":
                break

    return StreamingResponse(generator(), media_type="text/event-stream")


@app.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    bus: EventBus = app.state.event_bus
    result = bus.get_result(run_id)
    if result:
        return result.model_dump(mode="json")
    row = app.state.registry.get_run(run_id)
    if row:
        return row
    raise HTTPException(status_code=404, detail="Run not found")


@app.get("/registry")
async def registry() -> list[dict[str, Any]]:
    return app.state.registry.list_runs()


@app.post("/registry/{run_id}/production")
async def tag_production(run_id: str) -> dict[str, str]:
    app.state.registry.tag_production(run_id)
    return {"run_id": run_id, "status": "production"}


@app.get("/artifacts/{run_id}/download")
async def download_artifact(run_id: str) -> FileResponse:
    row = app.state.registry.get_run(run_id)
    path = app.state.store.resolve_path(run_id, row["artifact_path"] if row else None)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(path, filename=f"{run_id}.pkl")


@app.get("/reports/{run_id}")
async def report(run_id: str) -> FileResponse:
    path = get_settings().reports_dir / f"{run_id}.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(path, media_type="text/html")


@app.post("/predict")
async def predict(request: PredictRequest) -> dict[str, Any]:
    response = await asyncio.to_thread(app.state.chatbot.predict, request.run_id, request.feature_dict)
    return response.model_dump(mode="json")


@app.post("/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    async def generator():
        history = [item.model_dump() for item in request.history]
        try:
            async for chunk in app.state.chatbot.answer(request.run_id, request.message, history):
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
        except FileNotFoundError:
            message = f"I could not find a trained model artifact for run {request.run_id}. Train a model first, then ask again."
            yield f"data: {json.dumps({'chunk': message})}\n\n"
        except Exception as exc:  # never kill the SSE stream — always finish with a readable answer
            logger.exception("chat stream failed for run %s", request.run_id)
            message = f"Something went wrong while answering: {exc}. Please try again."
            yield f"data: {json.dumps({'chunk': message})}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(generator(), media_type="text/event-stream")


@app.get("/evaluations")
async def evaluations(limit: int = 50) -> list[dict[str, Any]]:
    return [record.model_dump(mode="json") for record in app.state.evaluator.store.recent(limit)]


@app.get("/evaluations/{run_id}")
async def evaluations_for_run(run_id: str) -> list[dict[str, Any]]:
    return [record.model_dump(mode="json") for record in app.state.evaluator.store.for_run(run_id)]


@app.post("/evaluations/chat")
async def evaluate_chat_turn(request: ChatTurnEvalRequest) -> dict[str, Any]:
    try:
        artifact = await asyncio.to_thread(app.state.chatbot.load, request.run_id)
        context_summary = json.dumps(app.state.chatbot._compact_context(artifact))[:4000]
    except Exception:
        context_summary = ""
    record = await app.state.evaluator.evaluate_chat_turn(request.run_id, request.question, request.answer, context_summary)
    return record.model_dump(mode="json")


@app.get("/telemetry/stream")
async def telemetry_stream(run_id: str | None = None, replay: int = 100) -> StreamingResponse:
    async def generator():
        try:
            async for event in get_telemetry().subscribe(run_id=run_id, replay=replay):
                yield f"data: {event.model_dump_json()}\n\n"
        except asyncio.CancelledError:
            return

    return StreamingResponse(generator(), media_type="text/event-stream")


@app.get("/telemetry/agents")
async def telemetry_agents() -> list[dict[str, Any]]:
    return get_telemetry().store.agent_snapshot()


@app.get("/telemetry/runs/{run_id}")
async def telemetry_run(run_id: str, after_id: int = 0) -> list[dict[str, Any]]:
    return [event.model_dump(mode="json") for event in get_telemetry().store.events_for_run(run_id, after_id=after_id)]


@app.get("/explain/{run_id}")
async def explain(run_id: str) -> dict[str, Any]:
    return {"feature_importances": app.state.chatbot.explain(run_id)}


@app.get("/cluster/{run_id}/{cluster_id}")
async def cluster(run_id: str, cluster_id: int) -> dict[str, Any]:
    return app.state.chatbot.profile_cluster(run_id, cluster_id)


@app.get("/data-stats/{run_id}/{column_name}")
async def data_stats(run_id: str, column_name: str) -> dict[str, Any]:
    return app.state.chatbot.data_stats(run_id, column_name)


@app.post("/drift/{run_id}")
async def drift(run_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    store: ArtifactStore = app.state.store
    run_dir = store.run_dir(run_id)
    incoming_path = run_dir / f"incoming_{file.filename}"
    with incoming_path.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)
    artifact = app.state.chatbot.load(run_id)
    training = pd.DataFrame(artifact.representative_rows)
    incoming = pd.read_csv(incoming_path, low_memory=False)
    return DriftMonitor().compare(training, incoming)
