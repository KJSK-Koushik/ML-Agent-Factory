from __future__ import annotations

import pandas as pd

from ml_factory.agents.data_processing import DataProcessingAgent
from ml_factory.common.artifacts import ArtifactStore
from ml_factory.common.schemas import PipelineRequest


def test_data_processing_drops_identifier_and_imputes(tmp_path) -> None:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "row_id": [1, 2, 3, 4, 4],
            "age": [20, None, 40, 1000, 1000],
            "city": ["a", None, "b", "b", "b"],
            "churn": [0, 1, 0, 1, 1],
        }
    ).to_csv(csv_path, index=False)
    store = ArtifactStore(tmp_path / "artifacts")
    response = DataProcessingAgent(store).process(
        PipelineRequest(run_id="run1", dataset_path=csv_path, problem_statement="predict churn", target_column="churn")
    )
    processed = store.load_dataframe(response.processed_path)
    assert "row_id" not in processed.columns
    assert processed.isna().sum().sum() == 0
    assert response.rows_after == 4

