from __future__ import annotations

import asyncio

import pytest

from ml_factory.evaluation.heuristics import cost_efficiency_score, execution_accuracy_score, latency_score, task_completion_score
from ml_factory.evaluation.judge import LLMJudge, _extract_json
from ml_factory.evaluation.metrics import EvalDimension, composite_score, grade_for
from ml_factory.evaluation.store import EvalStore
from ml_factory.evaluation.scorer import AgentEvaluator
from ml_factory.observability.states import AgentState, EventKind, TelemetryEvent


def event(kind: EventKind, state: AgentState | None = None, payload: dict | None = None, timestamp: str = "2026-06-12T10:00:00+00:00") -> TelemetryEvent:
    return TelemetryEvent(run_id="r1", agent="orchestrator", kind=kind, state=state, payload=payload or {}, timestamp=timestamp)


def test_task_completion_mapping():
    assert task_completion_score("pass") == 1.0
    assert task_completion_score("fail") == 0.4
    assert task_completion_score("fail_terminal") == 0.0


def test_execution_accuracy_penalizes_errors_and_retries():
    clean = [event(EventKind.iac_request), event(EventKind.iac_response)]
    assert execution_accuracy_score(clean)[0] == 1.0

    messy = [
        event(EventKind.iac_request),
        event(EventKind.iac_error),
        event(EventKind.state_change, state=AgentState.retrying),
    ]
    score, details = execution_accuracy_score(messy)
    assert score == pytest.approx(1.0 - 0.5 - 0.15)
    assert details["iac_errors"] == 1 and details["rework_retries"] == 1


def test_latency_score_uses_event_span():
    fast = [
        event(EventKind.activity, timestamp="2026-06-12T10:00:00+00:00"),
        event(EventKind.activity, timestamp="2026-06-12T10:01:00+00:00"),
    ]
    assert latency_score(fast)[0] == 1.0
    slow = [
        event(EventKind.activity, timestamp="2026-06-12T10:00:00+00:00"),
        event(EventKind.activity, timestamp="2026-06-12T10:10:00+00:00"),
    ]
    score, details = latency_score(slow)
    assert 0.0 < score < 1.0
    assert details["elapsed_seconds"] == 600.0
    over_budget = [
        event(EventKind.activity, timestamp="2026-06-12T10:00:00+00:00"),
        event(EventKind.activity, timestamp="2026-06-12T10:30:00+00:00"),
    ]
    assert latency_score(over_budget)[0] == 0.0


def test_cost_efficiency_from_usage_events():
    cheap = [event(EventKind.llm_usage, payload={"total_tokens": 1200, "cost": 0})]
    assert cost_efficiency_score(cheap)[0] == 1.0
    expensive = [event(EventKind.llm_usage, payload={"total_tokens": 50000, "cost": 0.4})]
    score, details = cost_efficiency_score(expensive)
    assert score == 0.1
    assert details["total_tokens"] == 50000


def test_composite_renormalizes_missing_dimensions():
    full = {dim.value: 1.0 for dim in EvalDimension}
    assert composite_score(full) == 1.0
    partial = {EvalDimension.task_completion.value: 1.0, EvalDimension.execution_accuracy.value: 1.0}
    assert composite_score(partial) == 1.0  # missing judge dims don't drag the score
    assert grade_for(0.95) == "excellent"
    assert grade_for(0.40) == "needs_attention"


def test_judge_json_extraction_tolerates_wrapping():
    raw = 'Here is my verdict:\n{"semantic_alignment": 0.9, "groundedness": 1.0, "clarity": 0.8, "reasoning": "good"}\nThanks!'
    assert _extract_json(raw)["semantic_alignment"] == 0.9
    assert _extract_json("no json here") is None


class FakeChain:
    models = ["fake-model"]

    def __init__(self, reply: str):
        self.reply = reply

    async def complete(self, messages, system=None, max_tokens=300, temperature=0.0):
        return self.reply


def test_judge_clamps_and_validates():
    judge = LLMJudge(FakeChain('{"semantic_alignment": 1.7, "groundedness": 0.9, "clarity": 0.8, "reasoning": "ok"}'))
    result = asyncio.run(judge.judge_chat_turn("q", "a"))
    assert result["semantic_alignment"] == 1.0  # clamped

    bad_judge = LLMJudge(FakeChain("not json at all"))
    assert asyncio.run(bad_judge.judge_chat_turn("q", "a")) is None


def test_judge_run_alignment_parses_dedicated_rubric():
    judge = LLMJudge(FakeChain('{"semantic_alignment": 0.95, "reasoning": "classification matches churn request"}'))
    result = asyncio.run(judge.judge_run_alignment("predict churn", {"verdict": "pass", "problem_type": "binary_classification"}))
    assert result == {"semantic_alignment": 0.95, "reasoning": "classification matches churn request"}
    assert asyncio.run(LLMJudge(FakeChain("garbage")).judge_run_alignment("predict churn", {})) is None


def test_evaluator_chat_turn_persists_record(tmp_path):
    store = EvalStore(db_path=tmp_path / "evals.sqlite3")
    judge = LLMJudge(FakeChain('{"semantic_alignment": 0.8, "groundedness": 0.9, "clarity": 0.7, "reasoning": "solid"}'))
    evaluator = AgentEvaluator(store=store, judge=judge)
    record = asyncio.run(evaluator.evaluate_chat_turn("r1", "what is the price?", "Estimated Price: Rs 1.01 Crore"))
    assert record.id is not None
    assert record.subject == "chat_turn"
    assert record.scores["semantic_alignment"] == 0.8
    assert record.scores["execution_accuracy"] == 0.9
    assert 0 < record.composite <= 1.0
    saved = store.for_run("r1")
    assert len(saved) == 1 and saved[0].grade == record.grade
