from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class ProblemType(str, Enum):
    binary_classification = "binary_classification"
    multiclass_classification = "multiclass_classification"
    regression = "regression"
    clustering = "clustering"
    text_classification = "text_classification"
    topic_modeling = "topic_modeling"


class Verdict(str, Enum):
    passed = "pass"
    failed = "fail"
    fail_terminal = "fail_terminal"


class ServiceHealth(BaseModel):
    service: str
    status: Literal["ok"] = "ok"


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    missing_pct: float
    unique_count: int
    is_target: bool = False


class ProblemClassification(BaseModel):
    problem_type: ProblemType
    target_column: str | None = None
    confidence: float
    reason: str
    text_column: str | None = None


class PipelineRequest(BaseModel):
    run_id: str
    dataset_path: Path
    problem_statement: str
    target_column: str | None = None
    rework_attempt: int = 0
    feedback: dict[str, Any] = Field(default_factory=dict)


class DataQualityReport(BaseModel):
    missing_pct_by_column: dict[str, float]
    outlier_pct_by_column: dict[str, float]
    class_imbalance_ratio: float | None = None
    high_correlation_pairs: list[dict[str, Any]] = Field(default_factory=list)
    score: float
    recommendations: list[str]


class DataProcessingResponse(BaseModel):
    run_id: str
    processed_path: Path
    target_column: str | None
    dataset_hash: str
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
    dropped_columns: list[str]
    quality_report: DataQualityReport
    column_profiles: list[ColumnProfile]


class FeatureEngineeringResponse(BaseModel):
    run_id: str
    features_path: Path
    target_path: Path | None = None
    metadata_path: Path
    feature_names: list[str]
    problem_type: ProblemType
    target_column: str | None
    training_statistics: dict[str, Any]
    dropped_features: list[str]


class TrainingResponse(BaseModel):
    run_id: str
    artifact_path: Path
    problem_type: ProblemType
    algorithm: str
    metrics: dict[str, float]
    hyperparameters: dict[str, Any]
    feature_importances: list[dict[str, Any]] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class ClusterProfile(BaseModel):
    cluster_id: int
    size: int
    differentiators: list[dict[str, Any]]
    summary: str


class UnsupervisedTrainingResponse(TrainingResponse):
    cluster_profiles: list[ClusterProfile] = Field(default_factory=list)


class EvaluationRequest(BaseModel):
    run_id: str
    artifact_path: Path
    problem_type: ProblemType
    metrics: dict[str, float]
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    quality_report: DataQualityReport | None = None
    rework_attempt: int = 0


class EvaluationResponse(BaseModel):
    run_id: str
    verdict: Verdict
    passed: bool
    threshold: float
    primary_metric: str
    primary_score: float
    feedback: dict[str, Any]
    message: str


class PipelineEvent(BaseModel):
    run_id: str
    event_type: str
    node: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    payload: dict[str, Any] = Field(default_factory=dict)


class PipelineResult(BaseModel):
    run_id: str
    verdict: Verdict
    problem_type: ProblemType
    artifact_path: Path | None = None
    report_path: Path | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    message: str


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system", "tool"]
    content: str


class ChatRequest(BaseModel):
    run_id: str
    message: str
    history: list[ChatMessage] = Field(default_factory=list)
    stream: bool = True


class PredictRequest(BaseModel):
    run_id: str
    feature_dict: dict[str, Any]


class ChatTurnEvalRequest(BaseModel):
    run_id: str
    question: str
    answer: str


class PredictResponse(BaseModel):
    prediction: Any
    confidence: float | None = None
    shap_values: dict[str, float] = Field(default_factory=dict)
    out_of_distribution: list[str] = Field(default_factory=list)

