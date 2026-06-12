from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from ml_factory.common.artifacts import ArtifactStore, ModelArtifact
from ml_factory.common.schemas import ClusterProfile, ProblemType, UnsupervisedTrainingResponse
from ml_factory.common.utils import to_jsonable


class UnsupervisedTrainingAgent:
    def __init__(self, store: ArtifactStore | None = None) -> None:
        self.store = store or ArtifactStore()

    def train(
        self,
        *,
        run_id: str,
        features_path: Path,
        metadata_path: Path,
        dataset_hash: str,
        quality_report: dict[str, Any],
    ) -> UnsupervisedTrainingResponse:
        X = self.store.load_dataframe(Path(features_path))
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        preprocessor = joblib.load(metadata["preprocessor_path"])
        transformed, pca = self._maybe_pca(X)
        candidates = self._candidate_clusterings(transformed)
        # Weight silhouette by coverage: DBSCAN's silhouette excludes noise points, so an
        # unpenalized comparison rewards models that discard most rows as noise. Negative
        # scores are left unweighted (shrinking them would reward low coverage instead).
        best = max(candidates, key=lambda item: item["silhouette"] * item["coverage"] if item["silhouette"] > 0 else item["silhouette"])
        profiles = self._profiles(X, best["labels"])
        model_bundle = {"algorithm": best["name"], "model": best["model"], "pca": pca, "labels": best["labels"]}
        artifact = ModelArtifact(
            run_id=run_id,
            problem_type=ProblemType.clustering,
            algorithm=best["name"],
            model=model_bundle,
            preprocessor=preprocessor,
            feature_names=X.columns.tolist(),
            target_column=None,
            training_statistics=metadata.get("training_statistics", {}),
            metrics={
                "silhouette": float(best["silhouette"]),
                "cluster_count": float(len(np.unique(best["labels"]))),
                "noise_fraction": float(1.0 - best["coverage"]),
            },
            dataset_hash=dataset_hash,
            hyperparameters=best["params"],
            cluster_profiles=[profile.model_dump() for profile in profiles],
            quality_report=quality_report,
            representative_rows=X.head(5).to_dict(orient="records"),
        )
        artifact_path = self.store.save_artifact(artifact)
        return UnsupervisedTrainingResponse(
            run_id=run_id,
            artifact_path=artifact_path,
            problem_type=ProblemType.clustering,
            algorithm=best["name"],
            metrics=artifact.metrics,
            hyperparameters=best["params"],
            diagnostics={"pca_applied": pca is not None},
            cluster_profiles=profiles,
        )

    def _maybe_pca(self, X: pd.DataFrame) -> tuple[np.ndarray, PCA | None]:
        if X.shape[1] <= 30:
            return X.to_numpy(), None
        pca = PCA(n_components=min(30, X.shape[0] - 1), random_state=42)
        return pca.fit_transform(X), pca

    def _candidate_clusterings(self, X: np.ndarray) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for k in range(2, min(10, len(X) - 1) + 1):
            model = KMeans(n_clusters=k, n_init="auto", random_state=42)
            labels = model.fit_predict(X)
            candidates.append(
                {"name": "kmeans", "model": model, "labels": labels, "silhouette": self._silhouette(X, labels), "coverage": 1.0, "params": {"k": k}}
            )
        for eps in np.linspace(0.3, 2.5, 8):
            model = DBSCAN(eps=float(eps), min_samples=5)
            labels = model.fit_predict(X)
            score = self._silhouette(X, labels)
            if score > -1:
                coverage = float((labels != -1).mean())
                candidates.append(
                    {"name": "dbscan", "model": model, "labels": labels, "silhouette": score, "coverage": coverage, "params": {"eps": float(eps)}}
                )
        for k in range(2, min(7, len(X) - 1) + 1):
            model = AgglomerativeClustering(n_clusters=k)
            labels = model.fit_predict(X)
            candidates.append(
                {"name": "agglomerative", "model": model, "labels": labels, "silhouette": self._silhouette(X, labels), "coverage": 1.0, "params": {"k": k}}
            )
        return candidates

    def _silhouette(self, X: np.ndarray, labels: np.ndarray) -> float:
        unique = set(labels.tolist()) - {-1}
        if len(unique) < 2:
            return -1.0
        mask = labels != -1
        if mask.sum() < 3:
            return -1.0
        return float(silhouette_score(X[mask], labels[mask]))

    def _profiles(self, X: pd.DataFrame, labels: np.ndarray) -> list[ClusterProfile]:
        labeled = X.copy()
        labeled["cluster"] = labels
        overall = X.mean(numeric_only=True)
        profiles: list[ClusterProfile] = []
        for cluster_id, group in labeled.groupby("cluster"):
            if cluster_id == -1:
                continue
            means = group.drop(columns=["cluster"]).mean(numeric_only=True)
            diffs = (means - overall).abs().sort_values(ascending=False).head(3)
            differentiators = [
                {"feature": feature, "cluster_mean": float(means[feature]), "overall_mean": float(overall[feature]), "delta": float(means[feature] - overall[feature])}
                for feature in diffs.index
            ]
            summary_bits = [
                f"{item['feature']} {'above' if item['delta'] >= 0 else 'below'} average ({item['cluster_mean']:.2f} vs {item['overall_mean']:.2f})"
                for item in differentiators
            ]
            profiles.append(
                ClusterProfile(
                    cluster_id=int(cluster_id),
                    size=int(len(group)),
                    differentiators=differentiators,
                    summary=f"Cluster {cluster_id}: " + ", ".join(summary_bits),
                )
            )
        return profiles

