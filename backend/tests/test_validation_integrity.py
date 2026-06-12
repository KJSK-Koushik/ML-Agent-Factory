from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from ml_factory.agents.feature_engineering import FeatureEngineeringAgent
from ml_factory.agents.nlp import NLPAgent
from ml_factory.agents.supervised_training import SupervisedTrainingAgent
from ml_factory.common.artifacts import ArtifactStore
from ml_factory.common.schemas import ProblemType


def test_feature_engineering_holds_out_rows_from_preprocessor_fit(tmp_path) -> None:
    rng = np.random.default_rng(0)
    n = 150
    df = pd.DataFrame(
        {
            "amount": rng.normal(size=n),
            "merchant": [f"m{i}" for i in range(n)],  # high cardinality -> target encoded
            "churn": rng.integers(0, 2, size=n),
        }
    )
    store = ArtifactStore(base_dir=tmp_path)
    processed_path = store.save_dataframe("run1", "processed.parquet", df)
    agent = FeatureEngineeringAgent(store=store)
    response = agent.engineer("run1", processed_path, ProblemType.binary_classification, "churn")

    metadata = json.loads(response.metadata_path.read_text(encoding="utf-8"))
    positions = metadata["validation_positions"]
    assert positions is not None
    assert len(positions) == 30  # 20% holdout
    assert len(set(positions)) == len(positions)
    assert all(0 <= p < n for p in positions)

    # The target encoder must never see holdout rows: merchants that only occur in
    # the holdout cannot have a learned mapping.
    preprocessor = joblib.load(metadata["preprocessor_path"])
    holdout_merchants = {f"m{p}" for p in positions}
    learned = set(preprocessor.target_encoder_.maps_.get("merchant", {}))
    assert learned.isdisjoint(holdout_merchants)

    # All rows are still transformed for downstream training.
    features = store.load_dataframe(response.features_path)
    assert len(features) == n


def test_trainer_uses_published_holdout_and_reports_cv_score(tmp_path) -> None:
    rng = np.random.default_rng(1)
    n = 40
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    y = pd.DataFrame({"target": (X["a"] + rng.normal(scale=0.5, size=n) > 0).astype(int)})

    store = ArtifactStore(base_dir=tmp_path)
    features_path = store.save_dataframe("run1", "features.parquet", X)
    target_path = store.save_dataframe("run1", "target.parquet", y)
    preprocessor_path = store.path_for("run1", "preprocessor.pkl")
    joblib.dump({"stub": True}, preprocessor_path)
    metadata_path = store.path_for("run1", "feature_metadata.json")
    validation_positions = list(range(32, 40))
    metadata_path.write_text(
        json.dumps(
            {
                "preprocessor_path": str(preprocessor_path),
                "training_statistics": {},
                "validation_positions": validation_positions,
            }
        ),
        encoding="utf-8",
    )

    agent = SupervisedTrainingAgent(store=store, hpo_trials=3)
    X_train, X_val, y_train, y_val = agent._holdout_split(
        X, y["target"].to_numpy(), {"validation_positions": validation_positions}, is_classification=True
    )
    assert list(X_val.index) == validation_positions
    assert len(X_train) == n - len(validation_positions)

    response = agent.train(
        run_id="run1",
        features_path=features_path,
        target_path=target_path,
        metadata_path=metadata_path,
        problem_type=ProblemType.binary_classification,
        dataset_hash="hash",
        target_column="target",
        quality_report={},
    )
    assert "cv_score" in response.metrics
    assert "validation_score" in response.metrics
    # HPO is tuned via inner CV, so the selection score must come from training folds,
    # not from the reported holdout.
    assert 0.0 <= response.metrics["cv_score"] <= 1.0


def test_nlp_classification_selects_by_cv_and_reports_holdout(tmp_path) -> None:
    positive = ["great product loved it"] * 15
    negative = ["terrible waste of money"] * 15
    df = pd.DataFrame({"review": positive + negative, "label": ["pos"] * 15 + ["neg"] * 15})
    store = ArtifactStore(base_dir=tmp_path)
    processed_path = store.save_dataframe("run1", "processed.parquet", df)
    agent = NLPAgent(store=store)
    response = agent.train(
        run_id="run1",
        processed_path=processed_path,
        text_column="review",
        target_column="label",
        problem_type=ProblemType.text_classification,
        dataset_hash="hash",
        quality_report={},
    )
    assert "cv_score" in response.metrics
    assert "f1" in response.metrics
