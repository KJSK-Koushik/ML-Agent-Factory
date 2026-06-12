from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ml_factory.common.schemas import DataQualityReport


class DataQualityAnalyzer:
    """Computes data quality diagnostics before model training."""

    def analyze(self, df: pd.DataFrame, target_column: str | None = None) -> DataQualityReport:
        missing = (df.isna().mean() * 100).round(3).to_dict()
        outliers = self._outlier_percentages(df)
        imbalance = self._class_imbalance(df[target_column]) if target_column and target_column in df else None
        correlations = self._high_correlations(df)
        recommendations = self._recommendations(missing, outliers, imbalance, correlations)
        score = self._score(missing, outliers, imbalance, correlations)
        return DataQualityReport(
            missing_pct_by_column={str(k): float(v) for k, v in missing.items()},
            outlier_pct_by_column=outliers,
            class_imbalance_ratio=imbalance,
            high_correlation_pairs=correlations,
            score=score,
            recommendations=recommendations,
        )

    def _outlier_percentages(self, df: pd.DataFrame) -> dict[str, float]:
        output: dict[str, float] = {}
        numeric = df.select_dtypes(include=[np.number])
        for column in numeric.columns:
            series = numeric[column].replace([np.inf, -np.inf], np.nan).dropna()
            if series.empty:
                output[column] = 0.0
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0 or not math.isfinite(float(iqr)):
                output[column] = 0.0
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            output[column] = float(((series < lower) | (series > upper)).mean() * 100)
        return output

    def _class_imbalance(self, series: pd.Series) -> float | None:
        clean = series.dropna()
        if clean.empty or clean.nunique() > max(20, len(clean) * 0.1):
            return None
        counts = clean.value_counts(normalize=True)
        return float(counts.min() / counts.max()) if len(counts) > 1 else 1.0

    def _high_correlations(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        numeric = df.select_dtypes(include=[np.number])
        if numeric.shape[1] < 2:
            return []
        corr = numeric.corr(numeric_only=True).abs()
        pairs: list[dict[str, Any]] = []
        for i, left in enumerate(corr.columns):
            for right in corr.columns[i + 1 :]:
                value = corr.loc[left, right]
                if pd.notna(value) and value >= 0.92:
                    pairs.append({"left": left, "right": right, "correlation": float(value)})
        return sorted(pairs, key=lambda item: item["correlation"], reverse=True)[:25]

    def _recommendations(
        self,
        missing: dict[str, float],
        outliers: dict[str, float],
        imbalance: float | None,
        correlations: list[dict[str, Any]],
    ) -> list[str]:
        recommendations: list[str] = []
        high_missing = [column for column, pct in missing.items() if pct > 30]
        if high_missing:
            recommendations.append(f"Review high-missing columns before training: {', '.join(high_missing[:5])}.")
        high_outliers = [column for column, pct in outliers.items() if pct > 8]
        if high_outliers:
            recommendations.append(f"Numeric columns with heavy tails will be clipped: {', '.join(high_outliers[:5])}.")
        if imbalance is not None and imbalance < 0.4:
            recommendations.append("Target classes are imbalanced; supervised training will enable SMOTE when safe.")
        if correlations:
            recommendations.append("Highly correlated numeric features were detected and redundant features may be dropped.")
        if not recommendations:
            recommendations.append("Dataset is healthy enough to proceed with automated training.")
        return recommendations

    def _score(
        self,
        missing: dict[str, float],
        outliers: dict[str, float],
        imbalance: float | None,
        correlations: list[dict[str, Any]],
    ) -> float:
        missing_penalty = min(35.0, float(np.mean(list(missing.values())) if missing else 0.0))
        outlier_penalty = min(20.0, float(np.mean(list(outliers.values())) if outliers else 0.0))
        imbalance_penalty = 0.0 if imbalance is None else max(0.0, (0.5 - imbalance) * 40)
        corr_penalty = min(15.0, len(correlations) * 1.5)
        return round(max(0.0, 100.0 - missing_penalty - outlier_penalty - imbalance_penalty - corr_penalty), 2)

