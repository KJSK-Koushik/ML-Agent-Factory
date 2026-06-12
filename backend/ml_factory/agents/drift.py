from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


class DriftMonitor:
    def compare(self, training: pd.DataFrame, incoming: pd.DataFrame) -> dict[str, object]:
        feature_results: list[dict[str, object]] = []
        for column in training.select_dtypes(include=[np.number]).columns:
            if column not in incoming.columns:
                continue
            train_series = training[column].dropna()
            incoming_series = pd.to_numeric(incoming[column], errors="coerce").dropna()
            if train_series.empty or incoming_series.empty:
                continue
            ks_stat, ks_p = ks_2samp(train_series, incoming_series)
            psi = self._psi(train_series, incoming_series)
            feature_results.append(
                {
                    "feature": column,
                    "ks_statistic": float(ks_stat),
                    "ks_p_value": float(ks_p),
                    "psi": float(psi),
                    "warning": psi > 0.2,
                }
            )
        overall = float(np.mean([item["psi"] for item in feature_results])) if feature_results else 0.0
        return {
            "overall_drift_score": overall,
            "retrain_recommended": overall > 0.2 or any(bool(item["warning"]) for item in feature_results),
            "features": feature_results,
        }

    def _psi(self, expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
        quantiles = np.linspace(0, 1, buckets + 1)
        edges = np.unique(np.quantile(expected, quantiles))
        if len(edges) < 3:
            return 0.0
        expected_counts, _ = np.histogram(expected, bins=edges)
        actual_counts, _ = np.histogram(actual, bins=edges)
        expected_pct = np.clip(expected_counts / max(1, expected_counts.sum()), 1e-6, None)
        actual_pct = np.clip(actual_counts / max(1, actual_counts.sum()), 1e-6, None)
        return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))

