from __future__ import annotations

import pandas as pd

from ml_factory.agents.supervised_training import SupervisedTrainingAgent


def test_smote_skips_when_minority_class_too_small() -> None:
    agent = SupervisedTrainingAgent(hpo_trials=3)
    X = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6]})
    y = pd.Series([0, 0, 0, 0, 0, 1])
    X_out, y_out = agent._apply_smote_if_safe(X, y, {})
    assert len(X_out) == len(X)
    assert y_out.tolist() == y.tolist()


def test_smote_runs_when_minority_has_enough_samples() -> None:
    agent = SupervisedTrainingAgent(hpo_trials=3)
    X = pd.DataFrame({"x": list(range(13)), "z": [1] * 10 + [0] * 3})
    y = pd.Series([0] * 10 + [1] * 3)
    X_out, y_out = agent._apply_smote_if_safe(X, y, {})
    assert len(X_out) > len(X)
    assert y_out.value_counts().min() == y_out.value_counts().max()
