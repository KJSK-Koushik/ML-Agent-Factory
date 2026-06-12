from __future__ import annotations

import pytest

from ml_factory.agents.chatbot import ArtifactChatbot
from ml_factory.common.artifacts import ArtifactStore, ModelArtifact
from ml_factory.common.registry import ExperimentRegistry
from ml_factory.common.schemas import ProblemType


@pytest.fixture
def chatbot(tmp_path):
    return ArtifactChatbot(store=ArtifactStore(tmp_path / "artifacts"), registry=ExperimentRegistry(tmp_path / "registry.sqlite3"))


@pytest.fixture
def artifact():
    return ModelArtifact(
        run_id="test-run",
        problem_type=ProblemType.regression,
        algorithm="random_forest",
        model=None,
        preprocessor=None,
        feature_names=["location", "total_sqft", "size", "bath"],
        target_column="price",
        training_statistics={
            "location": {"top_values": {"Whitefield": 120}},
            "total_sqft": {"mean": 1500.0, "std": 600.0},
            "size": {"top_values": {"2 BHK": 300}},
            "bath": {"mean": 2.1, "std": 0.8},
        },
        metrics={"r2": 0.77, "mae": 25.0},
        dataset_hash="abc",
        hyperparameters={},
    )


def test_compact_history_short_passthrough(chatbot):
    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    summary, recent = chatbot._compact_history(history)
    assert summary is None
    assert recent == history


def test_compact_history_long_never_starts_with_assistant(chatbot):
    # Build > 24000 chars so compaction kicks in, arranged so the naive tail
    # slice would start with an assistant message (the old API-400 bug).
    history = []
    for i in range(30):
        history.append({"role": "assistant", "content": f"answer {i} " + "x" * 900})
        history.append({"role": "user", "content": f"question {i} " + "y" * 900})
    summary, recent = chatbot._compact_history(history)
    assert summary is not None and len(summary) > 0
    assert recent[0]["role"] == "user"
    assert all(item["role"] in {"user", "assistant"} for item in recent)


def test_plain_question_with_colon_is_not_routed_to_prediction(chatbot, artifact):
    result = chatbot._contextual_feature_dict(artifact, "Question: how reliable is this model overall?", [])
    assert result == {}


def test_real_feature_input_is_routed_to_prediction(chatbot, artifact):
    result = chatbot._contextual_feature_dict(artifact, "Location: Whitefield, Size: 3 BHK, Sqft: 1500", [])
    assert result  # parsed and recognized as trained features


def test_follow_up_replays_only_known_features(chatbot, artifact):
    history_with_features = [{"role": "user", "content": "Location: Whitefield, Sqft: 1500"}]
    result = chatbot._contextual_feature_dict(artifact, "what is the estimated price?", history_with_features)
    assert result

    history_without_features = [{"role": "user", "content": "Note: just thinking out loud here"}]
    result = chatbot._contextual_feature_dict(artifact, "what is the estimated price?", history_without_features)
    assert result == {}
