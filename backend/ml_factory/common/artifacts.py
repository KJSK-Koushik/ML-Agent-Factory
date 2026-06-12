from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml_factory.common.config import get_settings
from ml_factory.common.schemas import ProblemType
from ml_factory.common.utils import to_jsonable


@dataclass
class ModelArtifact:
    run_id: str
    problem_type: ProblemType
    algorithm: str
    model: Any
    preprocessor: Any
    feature_names: list[str]
    target_column: str | None
    training_statistics: dict[str, Any]
    metrics: dict[str, float]
    dataset_hash: str
    hyperparameters: dict[str, Any]
    training_date: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    feature_importances: list[dict[str, Any]] = field(default_factory=list)
    shap_explainer: Any | None = None
    shap_background: Any | None = None
    cluster_profiles: list[dict[str, Any]] = field(default_factory=list)
    label_mapping: dict[str, Any] = field(default_factory=dict)
    quality_report: dict[str, Any] = field(default_factory=dict)
    representative_rows: list[dict[str, Any]] = field(default_factory=list)

    def context(self) -> dict[str, Any]:
        return to_jsonable(
            {
                "run_id": self.run_id,
                "problem_type": self.problem_type.value,
                "algorithm": self.algorithm,
                "feature_names": self.feature_names,
                "target_column": self.target_column,
                "training_statistics": self.training_statistics,
                "metrics": self.metrics,
                "dataset_hash": self.dataset_hash,
                "hyperparameters": self.hyperparameters,
                "training_date": self.training_date,
                "feature_importances": self.feature_importances,
                "cluster_profiles": self.cluster_profiles,
                "quality_report": self.quality_report,
                "representative_rows": self.representative_rows[:5],
            }
        )


class ArtifactStore:
    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or get_settings().artifacts_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: str) -> Path:
        path = self.base_dir / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def path_for(self, run_id: str, name: str) -> Path:
        return self.run_dir(run_id) / name

    def resolve_path(self, run_id: str, path: Path | str | None, fallback_name: str = "model.pkl") -> Path:
        if path is not None:
            candidate = Path(path)
            if candidate.exists():
                return candidate
            migrated = self.path_for(run_id, candidate.name or fallback_name)
            if migrated.exists():
                return migrated
        return self.path_for(run_id, fallback_name)

    def save_dataframe(self, run_id: str, name: str, df: pd.DataFrame) -> Path:
        path = self.path_for(run_id, name)
        df.to_parquet(path, index=False)
        return path

    def load_dataframe(self, path: Path) -> pd.DataFrame:
        return pd.read_parquet(path)

    def save_jsonable(self, run_id: str, name: str, payload: dict[str, Any]) -> Path:
        path = self.path_for(run_id, name)
        pd.Series([to_jsonable(payload)]).to_json(path, orient="records", indent=2)
        return path

    def save_artifact(self, artifact: ModelArtifact) -> Path:
        path = self.path_for(artifact.run_id, "model.pkl")
        joblib.dump(artifact, path)
        return path

    def load_artifact(self, path: Path) -> ModelArtifact:
        loaded = joblib.load(path)
        if not isinstance(loaded, ModelArtifact):
            raise TypeError(f"Expected ModelArtifact in {path}, got {type(loaded)!r}")
        return loaded


def detect_ood(feature_dict: dict[str, Any], statistics: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    for name, value in feature_dict.items():
        stats = statistics.get(name)
        if not isinstance(stats, dict) or "mean" not in stats or "std" not in stats:
            continue
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        std = float(stats.get("std") or 0.0)
        mean = float(stats.get("mean") or 0.0)
        min_value = float(stats.get("min") if stats.get("min") is not None else -np.inf)
        max_value = float(stats.get("max") if stats.get("max") is not None else np.inf)
        if std > 0 and abs(numeric_value - mean) > 3 * std:
            warnings.append(f"{name} is more than 3 standard deviations from training mean")
        elif numeric_value < min_value or numeric_value > max_value:
            warnings.append(f"{name} is outside the observed training range")
    return warnings
