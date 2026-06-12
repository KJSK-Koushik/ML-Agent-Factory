from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ml_factory.common.artifacts import ArtifactStore, ModelArtifact
from ml_factory.common.schemas import ProblemType, TrainingResponse
from ml_factory.common.utils import is_text_series


class NLPAgent:
    def __init__(self, store: ArtifactStore | None = None) -> None:
        self.store = store or ArtifactStore()

    def train(
        self,
        *,
        run_id: str,
        processed_path: Path,
        text_column: str | None,
        target_column: str | None,
        problem_type: ProblemType,
        dataset_hash: str,
        quality_report: dict[str, Any],
    ) -> TrainingResponse:
        df = self.store.load_dataframe(Path(processed_path))
        text_column = text_column or self._best_text_column(df)
        if text_column is None:
            raise ValueError("No text column found for NLP task")
        if problem_type == ProblemType.topic_modeling or not target_column:
            return self._topic_model(run_id, df, text_column, dataset_hash, quality_report)
        return self._text_classification(run_id, df, text_column, target_column, dataset_hash, quality_report)

    def _text_classification(
        self,
        run_id: str,
        df: pd.DataFrame,
        text_column: str,
        target_column: str,
        dataset_hash: str,
        quality_report: dict[str, Any],
    ) -> TrainingResponse:
        X = df[text_column].fillna("").astype(str)
        encoder = LabelEncoder()
        y = encoder.fit_transform(df[target_column].astype(str))
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None)
        candidates = {
            "tfidf_logistic": Pipeline([("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
            "tfidf_naive_bayes": Pipeline([("tfidf", TfidfVectorizer(max_features=30000)), ("clf", MultinomialNB())]),
        }
        average = "binary" if len(np.unique(y)) == 2 else "weighted"
        f1_scoring = "f1" if average == "binary" else "f1_weighted"
        # Pick the candidate by CV on the training split so the holdout stays unseen
        # until the final reported metrics; selecting on the holdout biases them upward.
        train_counts = pd.Series(y_train).value_counts()
        cv_splits = int(min(3, train_counts.min())) if len(train_counts) > 1 else 0
        scored = []
        for name, pipeline in candidates.items():
            selection_score = None
            if cv_splits >= 2:
                folds = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
                selection_score = float(np.mean(cross_val_score(pipeline, X_train, y_train, cv=folds, scoring=f1_scoring)))
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_val)
            holdout_f1 = float(f1_score(y_val, predictions, average=average, zero_division=0))
            scored.append(
                {
                    "name": name,
                    "model": pipeline,
                    "selection_score": holdout_f1 if selection_score is None else selection_score,
                    "metrics": {"f1": holdout_f1, "accuracy": float(accuracy_score(y_val, predictions))},
                }
            )
            if selection_score is not None:
                scored[-1]["metrics"]["cv_score"] = selection_score
        best = max(scored, key=lambda item: item["selection_score"])
        artifact = ModelArtifact(
            run_id=run_id,
            problem_type=ProblemType.text_classification,
            algorithm=best["name"],
            model=best["model"],
            preprocessor=None,
            feature_names=[text_column],
            target_column=target_column,
            training_statistics={text_column: {"dtype": "text", "non_empty": int((X.str.len() > 0).sum())}},
            metrics=best["metrics"],
            dataset_hash=dataset_hash,
            hyperparameters={},
            label_mapping={str(index): label for index, label in enumerate(encoder.classes_.tolist())},
            quality_report=quality_report,
            representative_rows=df[[text_column, target_column]].head(5).to_dict(orient="records"),
        )
        artifact_path = self.store.save_artifact(artifact)
        return TrainingResponse(
            run_id=run_id,
            artifact_path=artifact_path,
            problem_type=ProblemType.text_classification,
            algorithm=best["name"],
            metrics=best["metrics"],
            hyperparameters={},
            diagnostics={},
        )

    def _topic_model(self, run_id: str, df: pd.DataFrame, text_column: str, dataset_hash: str, quality_report: dict[str, Any]) -> TrainingResponse:
        texts = df[text_column].fillna("").astype(str)
        vectorizer = CountVectorizer(max_features=12000, stop_words="english")
        matrix = vectorizer.fit_transform(texts)
        best_topics = min(10, max(2, len(df) // 50))
        lda = LatentDirichletAllocation(n_components=best_topics, random_state=42, learning_method="batch")
        lda.fit(matrix)
        feature_names = vectorizer.get_feature_names_out()
        topic_summaries = []
        for topic_idx, topic in enumerate(lda.components_):
            words = [feature_names[i] for i in topic.argsort()[-8:][::-1]]
            topic_summaries.append({"topic": topic_idx, "words": words})
        artifact = ModelArtifact(
            run_id=run_id,
            problem_type=ProblemType.topic_modeling,
            algorithm="lda",
            model={"vectorizer": vectorizer, "model": lda, "topics": topic_summaries},
            preprocessor=None,
            feature_names=[text_column],
            target_column=None,
            training_statistics={text_column: {"dtype": "text", "documents": int(len(df))}},
            metrics={"topic_count": float(best_topics)},
            dataset_hash=dataset_hash,
            hyperparameters={"n_components": best_topics},
            quality_report=quality_report,
            representative_rows=df[[text_column]].head(5).to_dict(orient="records"),
        )
        artifact_path = self.store.save_artifact(artifact)
        return TrainingResponse(
            run_id=run_id,
            artifact_path=artifact_path,
            problem_type=ProblemType.topic_modeling,
            algorithm="lda",
            metrics=artifact.metrics,
            hyperparameters=artifact.hyperparameters,
            diagnostics={"topics": topic_summaries},
        )

    def _best_text_column(self, df: pd.DataFrame) -> str | None:
        object_columns = [column for column in df.columns if is_text_series(df[column])]
        if not object_columns:
            return None
        return max(object_columns, key=lambda column: df[column].fillna("").astype(str).str.len().mean())

