from __future__ import annotations

import pandas as pd

from ml_factory.common.problem_classifier import ProblemClassifier
from ml_factory.common.schemas import ProblemType


def test_keyword_override_clustering_wins_over_target_like_column() -> None:
    df = pd.DataFrame({"customer_id": [1, 2, 3], "churn": [0, 1, 0], "spend": [10, 20, 30]})
    result = ProblemClassifier().classify("segment customers into useful groups", df)
    assert result.problem_type == ProblemType.clustering
    assert result.target_column is None


def test_regression_keyword_prefers_numeric_target() -> None:
    df = pd.DataFrame({"customer": ["a", "b", "c"], "price": [10.2, 11.5, 13.1], "tier": ["x", "y", "x"]})
    result = ProblemClassifier().classify("predict price for the account", df)
    assert result.problem_type == ProblemType.regression
    assert result.target_column == "price"

