from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, BinaryIO, Callable, Iterable, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from ml_factory.agents.data_joiner import AutoDataJoiner
from ml_factory.agents.reporting import AutoReportGenerator
from ml_factory.common.artifacts import ArtifactStore
from ml_factory.common.config import get_settings
from ml_factory.common.http import AsyncRetryClient
from ml_factory.common.problem_classifier import ProblemClassifier
from ml_factory.common.registry import ExperimentRegistry
from ml_factory.common.schemas import EvaluationResponse, PipelineEvent, PipelineResult, ProblemClassification, ProblemType, Verdict
from ml_factory.common.utils import safe_read_csv
from ml_factory.observability import AgentState, get_telemetry

# Which factory agent executes each pipeline node, for state telemetry.
NODE_AGENT: dict[str, str] = {
    "classify": "orchestrator",
    "data_processing": "data_processing",
    "feature_engineering": "feature_engineering",
    "train_supervised": "supervised_training",
    "train_unsupervised": "unsupervised_training",
    "nlp_processing": "nlp",
    "evaluate": "evaluation",
    "finalize": "orchestrator",
}


NODE_PROGRESS_META: dict[str, dict[str, Any]] = {
    "classify": {
        "phase_label": "Understanding the problem",
        "expected_seconds": 2.0,
        "total_units": 1,
        "unit_label": "step",
        "status_message": "Reading your problem statement and dataset shape.",
    },
    "data_processing": {
        "phase_label": "Cleaning and profiling data",
        "expected_seconds": 8.0,
        "total_units": 6,
        "unit_label": "cleaning checks",
        "status_message": "Removing duplicates, detecting IDs, imputing gaps, clipping outliers, and building the data scorecard.",
    },
    "feature_engineering": {
        "phase_label": "Engineering model features",
        "expected_seconds": 10.0,
        "total_units": 6,
        "unit_label": "transform stages",
        "status_message": "Encoding categoricals, rescuing numeric strings, creating interactions, pruning unstable features, and scaling.",
    },
    "train_supervised": {
        "phase_label": "Training supervised models",
        "expected_seconds": 55.0,
        "total_units": 40,
        "unit_label": "HPO trials",
        "status_message": "Trying model families and hyperparameter trials, then selecting the best non-overfit model.",
    },
    "train_unsupervised": {
        "phase_label": "Searching cluster models",
        "expected_seconds": 18.0,
        "total_units": 25,
        "unit_label": "cluster candidates",
        "status_message": "Testing KMeans, DBSCAN, and Agglomerative candidates with silhouette scoring.",
    },
    "nlp_processing": {
        "phase_label": "Training NLP models",
        "expected_seconds": 14.0,
        "total_units": 2,
        "unit_label": "text models",
        "status_message": "Vectorizing text and comparing TF-IDF classifiers or topic models.",
    },
    "evaluate": {
        "phase_label": "Evaluating quality",
        "expected_seconds": 4.0,
        "total_units": 3,
        "unit_label": "checks",
        "status_message": "Comparing metrics against adaptive thresholds and preparing rework feedback if needed.",
    },
    "finalize": {
        "phase_label": "Finalizing artifact",
        "expected_seconds": 5.0,
        "total_units": 3,
        "unit_label": "outputs",
        "status_message": "Saving registry entry, model artifact, and downloadable report.",
    },
}


class PipelineState(TypedDict, total=False):
    run_id: str
    dataset_path: str
    problem_statement: str
    target_column: str | None
    classification: dict[str, Any]
    data: dict[str, Any]
    features: dict[str, Any]
    training: dict[str, Any]
    evaluation: dict[str, Any]
    feedback: dict[str, Any]
    rework_attempt: int
    result: dict[str, Any]


@dataclass
class ActiveRun:
    run_id: str
    started_at: float = field(default_factory=time.monotonic)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)


class ActiveRunRegistry:
    """Rejects duplicate submissions of work that is still in progress.

    A submission is "the same work" when problem statement, target column, and
    the byte content of every uploaded file all match. Entries live only in
    memory: a finished (or crashed-and-restarted) orchestrator frees the slot.
    """

    def __init__(self) -> None:
        self._by_fingerprint: dict[str, ActiveRun] = {}

    @staticmethod
    def fingerprint(problem_statement: str, target_column: str | None, files: Iterable[tuple[str, BinaryIO]]) -> str:
        digest = hashlib.sha256()
        digest.update(problem_statement.strip().lower().encode("utf-8"))
        digest.update(b"\x00")
        digest.update((target_column or "").strip().lower().encode("utf-8"))
        for name, handle in files:
            digest.update(b"\x00")
            digest.update((name or "").encode("utf-8"))
            digest.update(b"\x00")
            handle.seek(0)
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
            handle.seek(0)
        return digest.hexdigest()

    def lookup(self, fingerprint: str) -> ActiveRun | None:
        return self._by_fingerprint.get(fingerprint)

    def register(self, fingerprint: str, run_id: str) -> None:
        self._by_fingerprint[fingerprint] = ActiveRun(run_id=run_id)

    def release(self, run_id: str) -> None:
        for key, active in list(self._by_fingerprint.items()):
            if active.run_id == run_id:
                del self._by_fingerprint[key]


class EventBus:
    def __init__(self) -> None:
        self._queues: dict[str, asyncio.Queue[PipelineEvent]] = {}
        self._results: dict[str, PipelineResult] = {}

    def queue(self, run_id: str) -> asyncio.Queue[PipelineEvent]:
        if run_id not in self._queues:
            self._queues[run_id] = asyncio.Queue()
        return self._queues[run_id]

    async def emit(self, event: PipelineEvent) -> None:
        await self.queue(event.run_id).put(event)

    def set_result(self, result: PipelineResult) -> None:
        self._results[result.run_id] = result

    def get_result(self, run_id: str) -> PipelineResult | None:
        return self._results.get(run_id)


class PipelineOrchestrator:
    def __init__(
        self,
        *,
        event_bus: EventBus,
        client: AsyncRetryClient | None = None,
        store: ArtifactStore | None = None,
        registry: ExperimentRegistry | None = None,
    ) -> None:
        self.settings = get_settings()
        self.event_bus = event_bus
        self.client = client or AsyncRetryClient(timeout=900.0, source="orchestrator")
        self.store = store or ArtifactStore()
        self.registry = registry or ExperimentRegistry()
        self.classifier = ProblemClassifier()
        self.reporter = AutoReportGenerator()
        self.graph = self._build_graph()

    def new_run_id(self) -> str:
        return uuid.uuid4().hex

    async def save_uploads(self, run_id: str, upload_paths: list[Path]) -> Path:
        run_dir = self.store.run_dir(run_id)
        if len(upload_paths) == 1:
            return upload_paths[0]
        output = run_dir / "joined.csv"
        return AutoDataJoiner().execute(upload_paths, output)

    async def run(self, run_id: str, dataset_path: Path, problem_statement: str, target_column: str | None = None) -> PipelineResult:
        state: PipelineState = {
            "run_id": run_id,
            "dataset_path": str(dataset_path),
            "problem_statement": problem_statement,
            "target_column": target_column,
            "rework_attempt": 0,
            "feedback": {},
        }
        get_telemetry().set_state("orchestrator", AgentState.planning, run_id=run_id, activity="Classifying the problem and planning the pipeline")
        try:
            final_state = await self.graph.ainvoke(state)
            result = PipelineResult(**final_state["result"])
            self.event_bus.set_result(result)
            get_telemetry().set_state("orchestrator", AgentState.success, run_id=run_id, activity=f"Run finished: {result.verdict.value}")
            await self._emit(run_id, "verdict", "finalize", result.model_dump(mode="json"))
            return result
        except Exception as exc:
            classification = state.get("classification", {})
            problem_type = ProblemType(classification.get("problem_type", ProblemType.binary_classification.value))
            result = PipelineResult(
                run_id=run_id,
                verdict=Verdict.fail_terminal,
                problem_type=problem_type,
                message=f"Pipeline stopped before completion: {exc}",
            )
            get_telemetry().set_state("orchestrator", AgentState.failed, run_id=run_id, activity=str(exc)[:300])
            self.event_bus.set_result(result)
            await self._emit(run_id, "verdict", "finalize", result.model_dump(mode="json"))
            return result

    def _build_graph(self) -> Any:
        graph = StateGraph(PipelineState)
        graph.add_node("classify", self._classify)
        graph.add_node("data_processing", self._data_processing)
        graph.add_node("feature_engineering", self._feature_engineering)
        graph.add_node("train_supervised", self._train_supervised)
        graph.add_node("train_unsupervised", self._train_unsupervised)
        graph.add_node("train_nlp", self._train_nlp)
        graph.add_node("evaluate", self._evaluate)
        graph.add_node("finalize", self._finalize)
        graph.set_entry_point("classify")
        graph.add_edge("classify", "data_processing")
        graph.add_conditional_edges("data_processing", self._route_after_data, {"features": "feature_engineering", "nlp": "train_nlp"})
        graph.add_conditional_edges("feature_engineering", self._route_training, {"supervised": "train_supervised", "unsupervised": "train_unsupervised"})
        graph.add_edge("train_supervised", "evaluate")
        graph.add_edge("train_unsupervised", "evaluate")
        graph.add_edge("train_nlp", "evaluate")
        graph.add_conditional_edges(
            "evaluate",
            self._route_after_evaluation,
            {
                "rework_supervised": "train_supervised",
                "rework_unsupervised": "train_unsupervised",
                "rework_nlp": "train_nlp",
                "finalize": "finalize",
            },
        )
        graph.add_edge("finalize", END)
        return graph.compile()

    async def _classify(self, state: PipelineState) -> PipelineState:
        await self._emit_started(state["run_id"], "classify")
        df = safe_read_csv(Path(state["dataset_path"]))
        classification = self.classifier.classify(state["problem_statement"], df, state.get("target_column"))
        await self._emit(state["run_id"], "node_completed", "classify", classification.model_dump(mode="json"))
        return {"classification": classification.model_dump(mode="json"), "target_column": classification.target_column}

    async def _data_processing(self, state: PipelineState) -> PipelineState:
        payload = {
            "run_id": state["run_id"],
            "dataset_path": state["dataset_path"],
            "problem_statement": state["problem_statement"],
            "target_column": state.get("target_column"),
            "rework_attempt": state.get("rework_attempt", 0),
            "feedback": state.get("feedback", {}),
        }
        data = await self._run_with_progress(
            state["run_id"],
            "data_processing",
            lambda: self.client.post_json(f"{self.settings.data_processing_url}/process", payload),
        )
        await self._emit(state["run_id"], "node_completed", "data_processing", data)
        return {"data": data, "target_column": data.get("target_column")}

    async def _feature_engineering(self, state: PipelineState) -> PipelineState:
        payload = {
            "run_id": state["run_id"],
            "processed_path": state["data"]["processed_path"],
            "problem_type": state["classification"]["problem_type"],
            "target_column": state.get("target_column"),
        }
        features = await self._run_with_progress(
            state["run_id"],
            "feature_engineering",
            lambda: self.client.post_json(f"{self.settings.feature_engineering_url}/engineer", payload),
        )
        await self._emit(state["run_id"], "node_completed", "feature_engineering", features)
        return {"features": features}

    async def _train_supervised(self, state: PipelineState) -> PipelineState:
        payload = {
            "run_id": state["run_id"],
            "features_path": state["features"]["features_path"],
            "target_path": state["features"]["target_path"],
            "metadata_path": state["features"]["metadata_path"],
            "problem_type": state["classification"]["problem_type"],
            "dataset_hash": state["data"]["dataset_hash"],
            "target_column": state.get("target_column"),
            "quality_report": state["data"]["quality_report"],
            "feedback": state.get("feedback", {}),
        }
        training = await self._run_with_progress(
            state["run_id"],
            "train_supervised",
            lambda: self.client.post_json(f"{self.settings.supervised_training_url}/train", payload),
            {
                "attempt": state.get("rework_attempt", 0),
                "total_units": self.settings.hpo_trials,
                "expected_seconds": self._estimate_supervised_training_seconds(state),
            },
        )
        await self._emit(state["run_id"], "node_completed", "train_supervised", training)
        return {"training": training}

    async def _train_unsupervised(self, state: PipelineState) -> PipelineState:
        payload = {
            "run_id": state["run_id"],
            "features_path": state["features"]["features_path"],
            "metadata_path": state["features"]["metadata_path"],
            "dataset_hash": state["data"]["dataset_hash"],
            "quality_report": state["data"]["quality_report"],
        }
        training = await self._run_with_progress(
            state["run_id"],
            "train_unsupervised",
            lambda: self.client.post_json(f"{self.settings.unsupervised_training_url}/train", payload),
        )
        await self._emit(state["run_id"], "node_completed", "train_unsupervised", training)
        return {"training": training}

    async def _train_nlp(self, state: PipelineState) -> PipelineState:
        payload = {
            "run_id": state["run_id"],
            "processed_path": state["data"]["processed_path"],
            "text_column": state["classification"].get("text_column"),
            "target_column": state.get("target_column"),
            "problem_type": state["classification"]["problem_type"],
            "dataset_hash": state["data"]["dataset_hash"],
            "quality_report": state["data"]["quality_report"],
        }
        training = await self._run_with_progress(
            state["run_id"],
            "nlp_processing",
            lambda: self.client.post_json(f"{self.settings.nlp_url}/train", payload),
        )
        await self._emit(state["run_id"], "node_completed", "nlp_processing", training)
        return {"training": training}

    async def _evaluate(self, state: PipelineState) -> PipelineState:
        payload = {
            "run_id": state["run_id"],
            "artifact_path": state["training"]["artifact_path"],
            "problem_type": state["training"]["problem_type"],
            "metrics": state["training"]["metrics"],
            "diagnostics": state["training"].get("diagnostics", {}),
            "quality_report": state["data"]["quality_report"],
            "rework_attempt": state.get("rework_attempt", 0),
        }
        trainer_node = self._training_node(state)
        self._track_node(state["run_id"], trainer_node, AgentState.awaiting_peer_review, activity="Waiting for the evaluation agent's verdict on the trained model")
        evaluation = await self._run_with_progress(
            state["run_id"],
            "evaluate",
            lambda: self.client.post_json(f"{self.settings.evaluation_url}/evaluate", payload),
        )
        if evaluation["verdict"] == Verdict.failed.value:
            self._track_node(state["run_id"], trainer_node, AgentState.retrying, activity=f"Rework attempt {state.get('rework_attempt', 0) + 1}: {evaluation['message']}")
            await self._emit(state["run_id"], "rework_triggered", "evaluate", evaluation)
            return {"evaluation": evaluation, "feedback": evaluation["feedback"], "rework_attempt": state.get("rework_attempt", 0) + 1}
        self._track_node(state["run_id"], trainer_node, AgentState.success, activity=f"Peer review passed: {evaluation['message']}")
        await self._emit(state["run_id"], "node_completed", "evaluate", evaluation)
        return {"evaluation": evaluation}

    def _training_node(self, state: PipelineState) -> str:
        problem_type = ProblemType(state["classification"]["problem_type"])
        if problem_type == ProblemType.clustering:
            return "train_unsupervised"
        if problem_type in {ProblemType.text_classification, ProblemType.topic_modeling}:
            return "nlp_processing"
        return "train_supervised"

    async def _finalize(self, state: PipelineState) -> PipelineState:
        await self._emit_started(state["run_id"], "finalize")
        artifact = self.store.load_artifact(Path(state["training"]["artifact_path"]))
        report_path = self.reporter.generate(artifact)
        self.registry.record_run(
            run_id=state["run_id"],
            dataset_hash=state["data"]["dataset_hash"],
            problem_type=state["training"]["problem_type"],
            algorithm=state["training"]["algorithm"],
            hyperparameters=state["training"]["hyperparameters"],
            metrics=state["training"]["metrics"],
            artifact_path=Path(state["training"]["artifact_path"]),
        )
        result = PipelineResult(
            run_id=state["run_id"],
            verdict=Verdict(state["evaluation"]["verdict"]),
            problem_type=ProblemType(state["training"]["problem_type"]),
            artifact_path=Path(state["training"]["artifact_path"]),
            report_path=report_path,
            metrics=state["training"]["metrics"],
            message=state["evaluation"]["message"],
        )
        await self._emit(state["run_id"], "node_completed", "finalize", result.model_dump(mode="json"))
        return {"result": result.model_dump(mode="json")}

    def _route_after_data(self, state: PipelineState) -> str:
        problem_type = ProblemType(state["classification"]["problem_type"])
        return "nlp" if problem_type in {ProblemType.text_classification, ProblemType.topic_modeling} else "features"

    def _route_training(self, state: PipelineState) -> str:
        return "unsupervised" if ProblemType(state["classification"]["problem_type"]) == ProblemType.clustering else "supervised"

    def _route_after_evaluation(self, state: PipelineState) -> str:
        evaluation = EvaluationResponse(**state["evaluation"])
        if evaluation.verdict == Verdict.failed and state.get("rework_attempt", 0) <= self.settings.max_rework_attempts:
            problem_type = ProblemType(state["classification"]["problem_type"])
            if problem_type == ProblemType.clustering:
                return "rework_unsupervised"
            if problem_type in {ProblemType.text_classification, ProblemType.topic_modeling}:
                return "rework_nlp"
            return "rework_supervised"
        return "finalize"

    async def _emit(self, run_id: str, event_type: str, node: str, payload: dict[str, Any]) -> None:
        await self.event_bus.emit(PipelineEvent(run_id=run_id, event_type=event_type, node=node, payload=payload))

    async def _emit_started(self, run_id: str, node: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = self._progress_payload(node, started_at=time.monotonic(), overrides=overrides or {})
        self._track_node(run_id, node, AgentState.executing_tool)
        await self._emit(run_id, "node_started", node, payload)
        return payload

    def _track_node(self, run_id: str, node: str, state: AgentState, activity: str | None = None) -> None:
        agent = NODE_AGENT.get(node, node)
        meta = NODE_PROGRESS_META.get(node, {})
        get_telemetry().set_state(
            agent,
            state,
            run_id=run_id,
            activity=activity or str(meta.get("status_message", node)),
            node=node,
            phase_label=meta.get("phase_label"),
        )

    async def _run_with_progress(
        self,
        run_id: str,
        node: str,
        operation: Callable[[], Awaitable[dict[str, Any]]],
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        overrides = overrides or {}
        started_at = time.monotonic()
        self._track_node(run_id, node, AgentState.executing_tool)
        await self._emit(run_id, "node_started", node, self._progress_payload(node, started_at, overrides))
        task = asyncio.create_task(operation())
        try:
            while not task.done():
                await asyncio.sleep(2.0)
                if task.done():
                    break
                await self._emit(run_id, "node_progress", node, self._progress_payload(node, started_at, overrides))
            result = await task
        except Exception as exc:
            self._track_node(run_id, node, AgentState.failed, activity=str(exc)[:300])
            raise
        self._track_node(run_id, node, AgentState.success, activity=f"Completed in {time.monotonic() - started_at:.1f}s")
        return result

    def _progress_payload(self, node: str, started_at: float, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        meta = {**NODE_PROGRESS_META.get(node, {}), **(overrides or {})}
        elapsed = max(0.0, time.monotonic() - started_at)
        expected = float(meta.get("expected_seconds", 10.0))
        total_units = int(meta.get("total_units", 1))
        progress_pct = min(0.96, max(0.02, elapsed / expected)) if expected > 0 else 0.5
        current_unit = min(total_units, max(1, int(math.ceil(progress_pct * total_units))))
        eta_seconds = max(0.0, expected - elapsed)
        return {
            **meta,
            "elapsed_seconds": round(elapsed, 1),
            "expected_seconds": round(expected, 1),
            "eta_seconds": round(eta_seconds, 1),
            "progress_pct": round(progress_pct, 3),
            "current_unit": current_unit,
            "total_units": total_units,
        }

    def _estimate_supervised_training_seconds(self, state: PipelineState) -> float:
        rows = int(state.get("data", {}).get("rows_after", 0) or 0)
        features = len(state.get("features", {}).get("feature_names", []) or [])
        trials = max(1, int(self.settings.hpo_trials))
        if rows >= 10_000:
            per_trial = 13.0 + min(8.0, features / 20.0)
        elif rows >= 2_000:
            per_trial = 5.0 + min(5.0, features / 35.0)
        else:
            per_trial = 1.2 + min(2.0, features / 80.0)
        return round(max(45.0, 20.0 + trials * per_trial), 1)
