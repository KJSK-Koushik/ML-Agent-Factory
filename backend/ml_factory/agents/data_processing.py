from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

from ml_factory.agents.data_quality import DataQualityAnalyzer
from ml_factory.common.artifacts import ArtifactStore
from ml_factory.common.problem_classifier import ProblemClassifier
from ml_factory.common.schemas import ColumnProfile, DataProcessingResponse, PipelineRequest
from ml_factory.common.utils import dataframe_hash, safe_read_csv


class DataProcessingAgent:
    def __init__(self, store: ArtifactStore | None = None) -> None:
        self.store = store or ArtifactStore()
        self.quality = DataQualityAnalyzer()
        self.classifier = ProblemClassifier()

    def process(self, request: PipelineRequest) -> DataProcessingResponse:
        df = safe_read_csv(Path(request.dataset_path))
        rows_before, columns_before = df.shape
        classification = self.classifier.classify(request.problem_statement, df, request.target_column)
        target_column = request.target_column or classification.target_column
        quality_report = self.quality.analyze(df, target_column)

        cleaned = df.copy()
        cleaned = cleaned.replace([np.inf, -np.inf], np.nan).drop_duplicates()
        dropped: list[str] = []

        for column in list(cleaned.columns):
            if column == target_column:
                continue
            missing_pct = cleaned[column].isna().mean()
            if missing_pct > 0.80:
                cleaned = cleaned.drop(columns=[column])
                dropped.append(column)
                continue
            if self._looks_like_identifier(column, cleaned[column]):
                cleaned = cleaned.drop(columns=[column])
                dropped.append(column)

        if target_column and target_column in cleaned:
            cleaned = cleaned.dropna(subset=[target_column])

        cleaned = self._impute_missing(cleaned, target_column)
        cleaned = self._clip_outliers(cleaned, target_column)

        processed_path = self.store.save_dataframe(request.run_id, "processed.parquet", cleaned)
        profiles = [
            ColumnProfile(
                name=column,
                dtype=str(cleaned[column].dtype),
                missing_pct=float(cleaned[column].isna().mean() * 100),
                unique_count=int(cleaned[column].nunique(dropna=True)),
                is_target=column == target_column,
            )
            for column in cleaned.columns
        ]
        return DataProcessingResponse(
            run_id=request.run_id,
            processed_path=processed_path,
            target_column=target_column if target_column in cleaned.columns else None,
            dataset_hash=dataframe_hash(cleaned),
            rows_before=rows_before,
            rows_after=cleaned.shape[0],
            columns_before=columns_before,
            columns_after=cleaned.shape[1],
            dropped_columns=dropped,
            quality_report=quality_report,
            column_profiles=profiles,
        )

    def _looks_like_identifier(self, column: str, series: pd.Series) -> bool:
        lowered = column.lower()
        if lowered in {"id", "row_id", "index", "uuid"} or lowered.endswith("_id"):
            return True
        non_null = series.dropna()
        if len(non_null) < 10:
            return False
        unique_ratio = non_null.nunique() / len(non_null)
        mostly_monotonic = pd.api.types.is_numeric_dtype(non_null) and non_null.is_monotonic_increasing
        return unique_ratio > 0.985 and mostly_monotonic

    def _impute_missing(self, df: pd.DataFrame, target_column: str | None) -> pd.DataFrame:
        result = df.copy()
        numeric_columns = [column for column in result.select_dtypes(include=[np.number]).columns if column != target_column]
        small_gap_numeric = [column for column in numeric_columns if 0 < result[column].isna().mean() <= 0.10]
        large_gap_numeric = [column for column in numeric_columns if result[column].isna().mean() > 0.10]
        for column in small_gap_numeric:
            result[column] = result[column].fillna(result[column].median())
        if large_gap_numeric:
            imputer = KNNImputer(n_neighbors=min(5, max(1, len(result) - 1)))
            result[large_gap_numeric] = imputer.fit_transform(result[large_gap_numeric])
        for column in result.columns:
            if column == target_column or column in numeric_columns:
                continue
            if result[column].isna().any():
                mode = result[column].mode(dropna=True)
                result[column] = result[column].fillna(mode.iloc[0] if not mode.empty else "unknown")
        return result

    def _clip_outliers(self, df: pd.DataFrame, target_column: str | None) -> pd.DataFrame:
        result = df.copy()
        for column in result.select_dtypes(include=[np.number]).columns:
            if column == target_column:
                continue
            series = result[column].dropna()
            if series.empty:
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            result[column] = result[column].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return result

