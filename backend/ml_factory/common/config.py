from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_ROOT = PROJECT_ROOT / "runtime"


class Settings(BaseSettings):
    """Runtime settings shared by all services."""

    model_config = SettingsConfigDict(env_prefix="ML_FACTORY_", env_file=PROJECT_ROOT / ".env", extra="ignore")

    artifacts_dir: Path = Field(default=RUNTIME_ROOT / "artifacts")
    registry_path: Path = Field(default=RUNTIME_ROOT / "storage" / "experiments.sqlite3")
    reports_dir: Path = Field(default=RUNTIME_ROOT / "reports")
    max_rework_attempts: int = 5
    hpo_trials: int = 40
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-4-20250514"

    orchestrator_url: str = "http://localhost:8100"
    data_processing_url: str = "http://localhost:8101"
    feature_engineering_url: str = "http://localhost:8102"
    supervised_training_url: str = "http://localhost:8103"
    unsupervised_training_url: str = "http://localhost:8104"
    evaluation_url: str = "http://localhost:8105"
    nlp_url: str = "http://localhost:8106"

    def ensure_dirs(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
