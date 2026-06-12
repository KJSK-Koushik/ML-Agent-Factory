from __future__ import annotations

import json
import logging
import re
from typing import Any

from ml_factory.llm import FallbackChain, LLMError

logger = logging.getLogger("ml_factory.evaluation")

JUDGE_SYSTEM_PROMPT = (
    "You are a strict quality judge for an ML decision-assistant product. "
    "Score the assistant's answer on three dimensions, each 0.0-1.0:\n"
    "- semantic_alignment: does the answer actually address what the user asked?\n"
    "- groundedness: does it stick to the provided model/artifact facts without inventing numbers, trends, or claims?\n"
    "- clarity: is it readable, well-structured, decision-ready business language?\n"
    "Respond with ONLY a JSON object: "
    '{"semantic_alignment": <float>, "groundedness": <float>, "clarity": <float>, "reasoning": "<one sentence>"}'
)


RUN_JUDGE_SYSTEM_PROMPT = (
    "You judge whether an automated ML pipeline outcome matches a client's request. "
    "The pipeline does not converse; it builds and evaluates a model. Score semantic_alignment 0.0-1.0: "
    "did the system build the right kind of solution for the request — correct problem framing "
    "(e.g. churn prediction -> classification), a sensible target, and a successful, quality-checked outcome? "
    "Do not penalize the outcome for being technical. "
    'Respond with ONLY a JSON object: {"semantic_alignment": <float>, "reasoning": "<one sentence>"}'
)


def _extract_json(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class LLMJudge:
    """LLM-as-a-Judge over the OpenRouter fallback chain. Deterministic
    (temperature 0) so repeated evaluations of the same answer agree."""

    def __init__(self, chain: FallbackChain) -> None:
        self.chain = chain

    async def judge_chat_turn(self, question: str, answer: str, context_summary: str = "") -> dict[str, Any] | None:
        """Returns {semantic_alignment, groundedness, clarity, reasoning, judge_model}
        or None when judging is unavailable — callers renormalize weights then."""
        user_payload = json.dumps(
            {
                "user_question": question,
                "assistant_answer": answer,
                "artifact_facts_available_to_assistant": context_summary[:4000],
            },
            indent=2,
        )
        try:
            raw = await self.chain.complete(
                [{"role": "user", "content": user_payload}],
                system=JUDGE_SYSTEM_PROMPT,
                max_tokens=300,
                temperature=0.0,
            )
        except LLMError as exc:
            logger.warning("LLM judge unavailable: %s", exc)
            return None
        parsed = _extract_json(raw)
        if parsed is None:
            logger.warning("LLM judge returned unparseable output: %r", raw[:200])
            return None
        result: dict[str, Any] = {"reasoning": str(parsed.get("reasoning", ""))[:500]}
        for key in ("semantic_alignment", "groundedness", "clarity"):
            try:
                result[key] = max(0.0, min(1.0, float(parsed[key])))
            except (KeyError, TypeError, ValueError):
                return None
        return result

    async def judge_run_alignment(self, problem_statement: str, outcome: dict[str, Any]) -> dict[str, Any] | None:
        """Scores whether the pipeline built the right kind of solution for the
        client's request. Returns {semantic_alignment, reasoning} or None."""
        user_payload = json.dumps({"client_request": problem_statement, "pipeline_outcome": outcome}, indent=2, default=str)
        try:
            raw = await self.chain.complete(
                [{"role": "user", "content": user_payload}],
                system=RUN_JUDGE_SYSTEM_PROMPT,
                max_tokens=200,
                temperature=0.0,
            )
        except LLMError as exc:
            logger.warning("LLM run judge unavailable: %s", exc)
            return None
        parsed = _extract_json(raw)
        if parsed is None:
            logger.warning("LLM run judge returned unparseable output: %r", raw[:200])
            return None
        try:
            return {
                "semantic_alignment": max(0.0, min(1.0, float(parsed["semantic_alignment"]))),
                "reasoning": str(parsed.get("reasoning", ""))[:500],
            }
        except (KeyError, TypeError, ValueError):
            return None
