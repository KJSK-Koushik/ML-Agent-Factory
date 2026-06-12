from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from ml_factory.common.schemas import ProblemClassification, ProblemType
from ml_factory.common.utils import is_text_series


@dataclass(frozen=True)
class ProblemClassifier:
    """Problem classifier with keyword override before data heuristics."""

    target_hints: tuple[str, ...] = (
        "target",
        "label",
        "class",
        "churn",
        "default",
        "converted",
        "price",
        "sales",
        "revenue",
        "demand",
        "rating",
    )

    def classify(self, statement: str, df: pd.DataFrame, target_column: str | None = None) -> ProblemClassification:
        text = statement.lower()
        if re.search(r"\b(segment|cluster|persona|group customers|group users|cohort)\b", text):
            return ProblemClassification(problem_type=ProblemType.clustering, confidence=0.95, reason="keyword_override_clustering")
        if re.search(r"\b(topic|topics|theme|themes|lda)\b", text):
            text_col = self._find_text_column(df)
            return ProblemClassification(problem_type=ProblemType.topic_modeling, target_column=None, text_column=text_col, confidence=0.94, reason="keyword_override_topic")
        if re.search(r"\b(sentiment|review|text|nlp|classify emails|classify tickets)\b", text):
            return ProblemClassification(
                problem_type=ProblemType.text_classification,
                target_column=target_column or self._find_target(df),
                text_column=self._find_text_column(df),
                confidence=0.92,
                reason="keyword_override_nlp",
            )
        if re.search(r"\b(price|amount|revenue|sales|forecast|demand|value|score|predict .*cost|estimate)\b", text):
            target = target_column or self._find_target(df, prefer_numeric=True)
            return ProblemClassification(problem_type=ProblemType.regression, target_column=target, confidence=0.88, reason="keyword_override_regression")
        if re.search(r"\b(churn|default|fraud|convert|conversion|buy|cancel|renew|classify|predict whether)\b", text):
            target = target_column or self._find_target(df)
            return ProblemClassification(problem_type=ProblemType.binary_classification, target_column=target, confidence=0.88, reason="keyword_override_classification")

        target = target_column or self._find_target(df)
        if target is None:
            return ProblemClassification(problem_type=ProblemType.clustering, confidence=0.62, reason="no_target_detected")
        series = df[target].dropna()
        if pd.api.types.is_numeric_dtype(series):
            unique = series.nunique()
            if unique <= max(10, int(len(series) * 0.05)):
                problem_type = ProblemType.binary_classification if unique <= 2 else ProblemType.multiclass_classification
                return ProblemClassification(problem_type=problem_type, target_column=target, confidence=0.72, reason="numeric_low_cardinality_target")
            return ProblemClassification(problem_type=ProblemType.regression, target_column=target, confidence=0.70, reason="numeric_continuous_target")
        unique = series.nunique()
        problem_type = ProblemType.binary_classification if unique <= 2 else ProblemType.multiclass_classification
        return ProblemClassification(problem_type=problem_type, target_column=target, confidence=0.72, reason="categorical_target")

    def _find_target(self, df: pd.DataFrame, prefer_numeric: bool = False) -> str | None:
        lowered = {column.lower(): column for column in df.columns}
        for hint in self.target_hints:
            for lowered_name, original in lowered.items():
                if hint in lowered_name:
                    if not prefer_numeric or pd.api.types.is_numeric_dtype(df[original]):
                        return original
        candidates = [column for column in df.columns if not self._looks_like_identifier(column, df[column])]
        numeric_candidates = [column for column in candidates if pd.api.types.is_numeric_dtype(df[column])]
        if prefer_numeric and numeric_candidates:
            return numeric_candidates[-1]
        return candidates[-1] if candidates else None

    def _find_text_column(self, df: pd.DataFrame) -> str | None:
        object_columns = [column for column in df.columns if is_text_series(df[column])]
        if not object_columns:
            return None
        return max(object_columns, key=lambda column: df[column].dropna().astype(str).str.len().mean() if not df[column].dropna().empty else 0)

    def _looks_like_identifier(self, column: str, series: pd.Series) -> bool:
        lowered = column.lower()
        if lowered in {"id", "row_id", "index", "uuid"} or lowered.endswith("_id"):
            return True
        non_null = series.dropna()
        return len(non_null) > 0 and non_null.nunique() / len(non_null) > 0.98

