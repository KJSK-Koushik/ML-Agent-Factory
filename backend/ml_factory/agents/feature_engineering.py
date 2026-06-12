from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from ml_factory.common.artifacts import ArtifactStore
from ml_factory.common.schemas import FeatureEngineeringResponse, ProblemType
from ml_factory.common.utils import is_text_series, to_jsonable


class TargetEncoder:
    def __init__(self, smoothing: float = 10.0) -> None:
        self.smoothing = smoothing
        self.global_mean_: float = 0.0
        self.maps_: dict[str, dict[Any, float]] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series, columns: list[str]) -> "TargetEncoder":
        numeric_y = pd.to_numeric(y, errors="coerce")
        if numeric_y.isna().any():
            numeric_y = pd.Series(pd.factorize(y)[0], index=y.index)
        self.global_mean_ = float(numeric_y.mean())
        for column in columns:
            frame = pd.DataFrame({"feature": X[column].astype(str), "target": numeric_y})
            grouped = frame.groupby("feature")["target"].agg(["mean", "count"])
            smoothed = (grouped["mean"] * grouped["count"] + self.global_mean_ * self.smoothing) / (grouped["count"] + self.smoothing)
            self.maps_[column] = smoothed.to_dict()
        return self

    def transform(self, X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        output = pd.DataFrame(index=X.index)
        for column in columns:
            output[f"{column}__target"] = X[column].astype(str).map(self.maps_.get(column, {})).fillna(self.global_mean_)
        return output


class MLPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        low_cardinality: int = 20,
        medium_cardinality: int = 100,
        interaction_count: int = 4,
        max_correlation_features: int = 800,
    ) -> None:
        self.low_cardinality = low_cardinality
        self.medium_cardinality = medium_cardinality
        self.interaction_count = interaction_count
        self.max_correlation_features = max_correlation_features

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "MLPreprocessor":
        rescued = self._rescue_numeric_strings(X)
        self.numeric_columns_ = rescued.select_dtypes(include=[np.number]).columns.tolist()
        categorical = [column for column in rescued.columns if column not in self.numeric_columns_]
        self.low_card_cols_ = [column for column in categorical if rescued[column].nunique(dropna=True) <= self.low_cardinality]
        self.medium_card_cols_ = [
            column for column in categorical if self.low_cardinality < rescued[column].nunique(dropna=True) <= self.medium_cardinality
        ]
        self.high_card_cols_ = [column for column in categorical if rescued[column].nunique(dropna=True) > self.medium_cardinality]

        self.onehot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.ordinal_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        if self.low_card_cols_:
            self.onehot_.fit(rescued[self.low_card_cols_].astype(str))
        if self.medium_card_cols_:
            self.ordinal_.fit(rescued[self.medium_card_cols_].astype(str))
        self.target_encoder_ = TargetEncoder().fit(rescued, y if y is not None else pd.Series(0, index=X.index), self.high_card_cols_)

        base = self._base_transform(rescued)
        variances = base.var(numeric_only=True).sort_values(ascending=False)
        top = variances.head(self.interaction_count).index.tolist()
        self.interactions_ = [(top[i], top[j]) for i in range(len(top)) for j in range(i + 1, len(top))][: self.interaction_count]
        with_interactions = self._add_interactions(base)
        self.near_zero_ = [column for column in with_interactions.columns if with_interactions[column].nunique(dropna=True) <= 1]
        filtered = with_interactions.drop(columns=self.near_zero_, errors="ignore")
        self.correlated_drop_ = self._correlated_features(filtered)
        filtered = filtered.drop(columns=self.correlated_drop_, errors="ignore")
        self.scaler_ = StandardScaler()
        self.scaler_.fit(filtered.fillna(0.0))
        self.feature_names_ = filtered.columns.tolist()
        self.training_statistics_ = self._statistics(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        rescued = self._rescue_numeric_strings(X)
        base = self._base_transform(rescued)
        transformed = self._add_interactions(base)
        transformed = transformed.drop(columns=getattr(self, "near_zero_", []), errors="ignore")
        transformed = transformed.drop(columns=getattr(self, "correlated_drop_", []), errors="ignore")
        transformed = transformed.reindex(columns=self.feature_names_, fill_value=0.0)
        scaled = self.scaler_.transform(transformed.fillna(0.0))
        return pd.DataFrame(scaled, columns=self.feature_names_, index=X.index)

    def _rescue_numeric_strings(self, X: pd.DataFrame) -> pd.DataFrame:
        output = X.copy()
        for column in output.columns:
            if not is_text_series(output[column]):
                continue
            converted = output[column].map(self._parse_numeric_like)
            if converted.notna().mean() >= 0.80:
                output[column] = converted
        return output

    def _parse_numeric_like(self, value: Any) -> float | None:
        if pd.isna(value):
            return None
        text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
        range_match = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*[-:]\s*(-?\d+(?:\.\d+)?)", text)
        if range_match:
            return (float(range_match.group(1)) + float(range_match.group(2))) / 2.0
        try:
            return float(text)
        except ValueError:
            return None

    def _base_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []
        if self.numeric_columns_:
            parts.append(X.reindex(columns=self.numeric_columns_).apply(pd.to_numeric, errors="coerce").fillna(0.0))
        if self.low_card_cols_:
            encoded = self.onehot_.transform(X[self.low_card_cols_].astype(str))
            names = self.onehot_.get_feature_names_out(self.low_card_cols_)
            parts.append(pd.DataFrame(encoded, columns=names, index=X.index))
        if self.medium_card_cols_:
            encoded = self.ordinal_.transform(X[self.medium_card_cols_].astype(str))
            parts.append(pd.DataFrame(encoded, columns=[f"{column}__ordinal" for column in self.medium_card_cols_], index=X.index))
        if self.high_card_cols_:
            parts.append(self.target_encoder_.transform(X, self.high_card_cols_))
        return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=X.index)

    def _add_interactions(self, X: pd.DataFrame) -> pd.DataFrame:
        output = X.copy()
        for left, right in getattr(self, "interactions_", []):
            if left in output and right in output:
                output[f"{left}__x__{right}"] = output[left] * output[right]
        return output

    def _correlated_features(self, X: pd.DataFrame) -> list[str]:
        if X.shape[1] < 2:
            return []
        if X.shape[1] > self.max_correlation_features:
            variances = X.var(numeric_only=True).sort_values(ascending=False)
            protected = set(variances.head(self.max_correlation_features).index)
            return [column for column in X.columns if column not in protected]
        corr = X.corr(numeric_only=True).abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        return [column for column in upper.columns if any(upper[column] > 0.97)]

    def _statistics(self, X: pd.DataFrame) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        for column in X.columns:
            series = X[column]
            if pd.api.types.is_numeric_dtype(series):
                stats[column] = {
                    "dtype": str(series.dtype),
                    "mean": float(series.mean()) if not series.dropna().empty else None,
                    "std": float(series.std()) if not series.dropna().empty else None,
                    "min": float(series.min()) if not series.dropna().empty else None,
                    "max": float(series.max()) if not series.dropna().empty else None,
                }
            else:
                stats[column] = {
                    "dtype": str(series.dtype),
                    "top_values": series.astype(str).value_counts().head(10).to_dict(),
                    "unique_count": int(series.nunique(dropna=True)),
                }
        return stats


class FeatureEngineeringAgent:
    def __init__(self, store: ArtifactStore | None = None) -> None:
        self.store = store or ArtifactStore()

    def engineer(self, run_id: str, processed_path: Path, problem_type: ProblemType, target_column: str | None) -> FeatureEngineeringResponse:
        df = self.store.load_dataframe(Path(processed_path))
        if target_column and target_column in df.columns:
            X = df.drop(columns=[target_column])
            y = df[target_column]
        else:
            X = df
            y = None
        # Fit the preprocessor (target encoder, scaler, interaction/correlation selection)
        # only on the training rows: the held-out rows must stay unseen end to end or the
        # trainer's validation metrics are optimistically biased.
        validation_positions = self._validation_positions(y, problem_type) if y is not None else None
        preprocessor = MLPreprocessor()
        if validation_positions is not None:
            train_positions = np.setdiff1d(np.arange(len(X)), validation_positions)
            preprocessor.fit(X.iloc[train_positions], y.iloc[train_positions])
        else:
            preprocessor.fit(X, y)
        X_transformed = preprocessor.transform(X)
        features_path = self.store.save_dataframe(run_id, "features.parquet", X_transformed)
        target_path = self.store.save_dataframe(run_id, "target.parquet", pd.DataFrame({"target": y})) if y is not None else None
        preprocessor_path = self.store.path_for(run_id, "preprocessor.pkl")
        joblib.dump(preprocessor, preprocessor_path)
        metadata = {
            "preprocessor_path": str(preprocessor_path),
            "feature_names": preprocessor.feature_names_,
            "training_statistics": to_jsonable(preprocessor.training_statistics_),
            "dropped_features": list(preprocessor.near_zero_) + list(preprocessor.correlated_drop_),
            "validation_positions": validation_positions.tolist() if validation_positions is not None else None,
        }
        metadata_path = self.store.path_for(run_id, "feature_metadata.json")
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return FeatureEngineeringResponse(
            run_id=run_id,
            features_path=features_path,
            target_path=target_path,
            metadata_path=metadata_path,
            feature_names=preprocessor.feature_names_,
            problem_type=problem_type,
            target_column=target_column,
            training_statistics=metadata["training_statistics"],
            dropped_features=metadata["dropped_features"],
        )

    def _validation_positions(self, y: pd.Series, problem_type: ProblemType) -> np.ndarray | None:
        if len(y) < 10:
            return None
        stratify = None
        if problem_type in {ProblemType.binary_classification, ProblemType.multiclass_classification}:
            counts = y.astype(str).value_counts()
            if len(counts) > 1 and counts.min() >= 2:
                stratify = y.astype(str)
        _, validation_positions = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=stratify)
        return np.sort(validation_positions)
