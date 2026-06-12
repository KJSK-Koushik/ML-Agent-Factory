from __future__ import annotations

import pandas as pd

from ml_factory.agents.feature_engineering import MLPreprocessor


def test_feature_engineering_rescues_ranges_and_encodes_cardinality() -> None:
    X = pd.DataFrame(
        {
            "income_band": ["1000-1500", "1500-2000", "1000-1500", "2000-2500"],
            "city": ["a", "b", "a", "c"],
            "merchant": ["m1", "m2", "m3", "m4"],
            "age": [20, 30, 40, 50],
        }
    )
    y = pd.Series([0, 1, 0, 1])
    preprocessor = MLPreprocessor(low_cardinality=2, medium_cardinality=3, interaction_count=2)
    transformed = preprocessor.fit(X, y).transform(X)
    assert "income_band" in preprocessor.numeric_columns_
    assert "city" in preprocessor.medium_card_cols_
    assert transformed.shape[0] == 4
    assert list(transformed.columns) == preprocessor.feature_names_
