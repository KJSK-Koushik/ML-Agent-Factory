from __future__ import annotations

import logging
from typing import Any

from ml_factory.evaluation.heuristics import (
    cost_efficiency_score,
    execution_accuracy_score,
    latency_score,
    task_completion_score,
)
from ml_factory.evaluation.judge import LLMJudge
from ml_factory.evaluation.metrics import EvalDimension, EvalRecord, composite_score, grade_for
from ml_factory.evaluation.store import EvalStore
from ml_factory.llm import get_chat_llm
from ml_factory.observability import EventKind, get_telemetry

logger = logging.getLogger("ml_factory.evaluation")


class AgentEvaluator:
    """Scores pipeline runs and chat turns. Heuristic dimensions are computed from
    telemetry (free, always available); semantic dimensions come from the LLM judge
    when a provider is configured. Missing dimensions renormalize the composite."""

    def __init__(self, store: EvalStore | None = None, judge: LLMJudge | None = None) -> None:
        self.store = store or EvalStore()
        if judge is not None:
            self.judge = judge
        else:
            chain = get_chat_llm()
            self.judge = LLMJudge(chain) if chain is not None else None

    async def evaluate_run(
        self,
        run_id: str,
        problem_statement: str,
        verdict: str,
        message: str,
        metrics: dict[str, float] | None = None,
        problem_type: str | None = None,
    ) -> EvalRecord:
        events = get_telemetry().store.events_for_run(run_id)
        scores: dict[str, float] = {EvalDimension.task_completion.value: task_completion_score(verdict)}
        details: dict[str, Any] = {"verdict": verdict, "message": message}

        accuracy, accuracy_details = execution_accuracy_score(events)
        scores[EvalDimension.execution_accuracy.value] = accuracy
        details.update(accuracy_details)

        latency, latency_details = latency_score(events)
        if latency is not None:
            scores[EvalDimension.latency.value] = latency
            details.update(latency_details)

        cost, cost_details = cost_efficiency_score(events)
        scores[EvalDimension.cost_efficiency.value] = cost
        details.update(cost_details)

        judge_model = None
        if self.judge is not None and verdict in {"pass", "fail"}:
            outcome = {"verdict": verdict, "message": message, "problem_type": problem_type, "metrics": metrics or {}}
            judged = await self.judge.judge_run_alignment(problem_statement, outcome)
            if judged is not None:
                scores[EvalDimension.semantic_alignment.value] = judged["semantic_alignment"]
                details["judge_reasoning"] = judged["reasoning"]
                judge_model = self.judge.chain.models[0]

        return self._finalize(run_id, "pipeline_run", scores, details, judge_model)

    async def evaluate_chat_turn(self, run_id: str, question: str, answer: str, context_summary: str = "") -> EvalRecord:
        scores: dict[str, float] = {EvalDimension.task_completion.value: 1.0 if answer.strip() else 0.0}
        details: dict[str, Any] = {"question": question[:500], "answer_chars": len(answer)}
        judge_model = None
        if self.judge is not None:
            judged = await self.judge.judge_chat_turn(question, answer, context_summary)
            if judged is not None:
                scores[EvalDimension.semantic_alignment.value] = judged["semantic_alignment"]
                # For a chat turn, "execution accuracy" is how faithfully the answer
                # used the artifact facts rather than inventing its own.
                scores[EvalDimension.execution_accuracy.value] = judged["groundedness"]
                details["clarity"] = judged["clarity"]
                details["judge_reasoning"] = judged["reasoning"]
                judge_model = self.judge.chain.models[0]
        return self._finalize(run_id, "chat_turn", scores, details, judge_model)

    def _finalize(self, run_id: str, subject: str, scores: dict[str, float], details: dict[str, Any], judge_model: str | None) -> EvalRecord:
        composite = composite_score(scores)
        record = EvalRecord(
            run_id=run_id,
            subject=subject,
            scores=scores,
            composite=composite,
            grade=grade_for(composite),
            judge_model=judge_model,
            details=details,
        )
        self.store.save(record)
        try:
            get_telemetry().emit(
                "evaluator",
                EventKind.activity,
                run_id=run_id,
                activity=f"{subject} scored {composite:.2f} ({record.grade})",
                payload={"scores": scores},
            )
        except Exception:
            logger.exception("failed to emit evaluation telemetry (ignored)")
        return record
