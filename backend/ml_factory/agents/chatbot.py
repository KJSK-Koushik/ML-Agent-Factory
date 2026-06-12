from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncGenerator

import numpy as np
import pandas as pd

from ml_factory.common.artifacts import ArtifactStore, ModelArtifact, detect_ood
from ml_factory.common.registry import ExperimentRegistry
from ml_factory.common.schemas import PredictResponse, ProblemType
from ml_factory.common.utils import to_jsonable
from ml_factory.llm import LLMError, LLMMessage, LLMStreamInterruptedError, get_chat_llm


@dataclass(frozen=True)
class CachedArtifact:
    path: Path
    modified_ns: int
    loaded_at: float
    artifact: ModelArtifact


class ArtifactChatbot:
    def __init__(self, store: ArtifactStore | None = None, registry: ExperimentRegistry | None = None, cache_ttl_seconds: int = 300) -> None:
        self.store = store or ArtifactStore()
        self.registry = registry or ExperimentRegistry()
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cache: dict[str, CachedArtifact] = {}

    def load(self, run_id: str) -> ModelArtifact:
        registry_row = self.registry.get_run(run_id)
        path = self.store.resolve_path(run_id, registry_row["artifact_path"] if registry_row else None)
        modified_ns = path.stat().st_mtime_ns
        cached = self._cache.get(run_id)
        now = time.monotonic()
        if cached and cached.path == path and cached.modified_ns == modified_ns and now - cached.loaded_at < self.cache_ttl_seconds:
            return cached.artifact
        artifact = self.store.load_artifact(path)
        self._cache[run_id] = CachedArtifact(path=path, modified_ns=modified_ns, loaded_at=now, artifact=artifact)
        return artifact

    def predict(self, run_id: str, feature_dict: dict[str, Any]) -> PredictResponse:
        artifact = self.load(run_id)
        prepared, _ = self._prepare_feature_dict(artifact, feature_dict)
        prediction_input = pd.DataFrame([prepared])
        if artifact.problem_type == ProblemType.text_classification:
            text = next(iter(prepared.values()))
            raw_prediction = artifact.model.predict([str(text)])[0]
            confidence = self._confidence(artifact.model, [str(text)])
        else:
            X = artifact.preprocessor.transform(prediction_input) if artifact.preprocessor is not None else prediction_input
            raw_prediction = artifact.model.predict(X)[0]
            confidence = self._confidence(artifact.model, X)
        label = artifact.label_mapping.get(str(raw_prediction), raw_prediction)
        return PredictResponse(
            prediction=to_jsonable(label),
            confidence=confidence,
            shap_values=self._shap_values(artifact, prediction_input),
            out_of_distribution=detect_ood(prepared, artifact.training_statistics),
        )

    def explain(self, run_id: str) -> list[dict[str, Any]]:
        return self.load(run_id).feature_importances

    def profile_cluster(self, run_id: str, cluster_id: int) -> dict[str, Any]:
        artifact = self.load(run_id)
        for profile in artifact.cluster_profiles:
            if int(profile.get("cluster_id", -999)) == cluster_id:
                return profile
        raise ValueError(f"Cluster {cluster_id} was not found in run {run_id}")

    def data_stats(self, run_id: str, column_name: str) -> dict[str, Any]:
        artifact = self.load(run_id)
        stats = artifact.training_statistics.get(column_name)
        if stats is None:
            raise ValueError(f"Column {column_name} was not found in training statistics")
        return stats

    async def answer(self, run_id: str, message: str, history: list[dict[str, str]] | None = None) -> AsyncGenerator[str, None]:
        history = history or []
        artifact = await asyncio.to_thread(self.load, run_id)
        feature_dict = self._contextual_feature_dict(artifact, message, history)
        if feature_dict:
            payload = await asyncio.to_thread(self._build_prediction_payload, run_id, artifact, feature_dict)
            async for chunk in self._stream_decision_narrative(artifact, payload, message):
                yield chunk
            return
        deterministic = await asyncio.to_thread(self._deterministic_answer, run_id, artifact, message, history)
        if deterministic is not None:
            yield deterministic
            return
        llm = get_chat_llm()
        if llm is None:
            yield self._fallback_answer(artifact, message)
            return
        history_summary, messages = self._compact_history(history)
        messages.append({"role": "user", "content": message})
        system_prompt = self._system_prompt(artifact, history_summary)
        yielded = False
        try:
            async for text in llm.stream_chat(messages, system=system_prompt, max_tokens=1200):
                yielded = True
                yield text
        except LLMStreamInterruptedError:
            yield "\n\n[The language model connection dropped mid-answer. Grounded summary instead:]\n"
            yield self._fallback_answer(artifact, message)
        except LLMError:
            if yielded:
                yield "\n\n[The response was cut short by a provider error. Please ask again.]"
            else:
                yield self._fallback_answer(artifact, message)

    def _deterministic_answer(self, run_id: str, artifact: ModelArtifact, message: str, history: list[dict[str, str]]) -> str | None:
        lower = message.lower()
        what_if = self._parse_what_if(message, history)
        if what_if:
            base, changed = what_if
            before = self.predict(run_id, base)
            after = self.predict(run_id, changed)
            before_conf = before.confidence or 0.0
            after_conf = after.confidence or 0.0
            return (
                "What-if result from the saved pkl:\n"
                f"- Before: {before.prediction} confidence={before_conf:.3f}\n"
                f"- After: {after.prediction} confidence={after_conf:.3f}\n"
                f"- Confidence delta: {after_conf - before_conf:+.3f}"
            )
        stats_match = re.search(r"(?:stats|statistics|average|mean|distribution)\s+(?:for|of)?\s*['\"]?([A-Za-z_][\w ]*)['\"]?", message, re.IGNORECASE)
        if stats_match:
            column = stats_match.group(1).strip().replace(" ", "_")
            stats = artifact.training_statistics.get(column)
            if stats is None:
                stats = self._find_column_stats(artifact, column)
            if stats is not None:
                return f"Training statistics for `{column}` from the saved artifact:\n```json\n{json.dumps(to_jsonable(stats), indent=2)}\n```"
        if ("top" in lower or "main" in lower or "key" in lower) and ("driver" in lower or "importance" in lower or "feature" in lower):
            top = artifact.feature_importances[: self._extract_int(message, default=5)]
            if not top:
                return "This artifact does not contain feature-importance values. I can still answer using metrics, predictions, or cluster profiles if available."
            return (
                "Main decision drivers stored in the model artifact:\n"
                + "\n".join(f"- {self._human_feature(str(item['feature']))}: {float(item['importance']):.4f}" for item in top)
                + "\nUse these as directional signals, not causal proof."
            )
        if "metric" in lower or "score" in lower or "f1" in lower or "r2" in lower or "silhouette" in lower:
            return "Metrics cited from the saved evaluation report:\n" + "\n".join(f"- {key}: {value:.4f}" for key, value in artifact.metrics.items())
        if any(phrase in lower for phrase in ["better decision", "make a decision", "can this help", "should i use", "how useful"]):
            return self._decision_use_answer(artifact)
        cluster_match = re.search(r"cluster\s+(\d+)", lower)
        if cluster_match:
            profile = next((item for item in artifact.cluster_profiles if int(item.get("cluster_id", -1)) == int(cluster_match.group(1))), None)
            if profile:
                return str(profile.get("summary"))
        return None

    def _fallback_answer(self, artifact: ModelArtifact, message: str) -> str:
        context = artifact.context()
        required = ", ".join(list(artifact.training_statistics.keys())[:8])
        return (
            "I am ready to help you make a decision from this trained model. "
            f"This artifact is a `{context['problem_type']}` model trained with `{context['algorithm']}`. "
            f"You can ask in normal language, for example: `Location: Whitefield, Size: 3 BHK, Sqft: 1500`. "
            f"Fields I know from training include: {required}. "
            "I will answer with an estimate, range, insight, and recommendation."
        )

    def _system_prompt(self, artifact: ModelArtifact, history_summary: str | None = None) -> str:
        context = json.dumps(self._compact_context(artifact), indent=2)
        prompt = (
            "You are the ML Factory decision assistant. Help clients decide what to do using only the saved model artifact. "
            "Use plain business language: estimate, confidence/uncertainty, key drivers, risks, and recommended next step. "
            "Never invent metrics, prices, market facts, units, or dataset values not present in the artifact context. "
            "When mentioning a metric, say it comes from the saved evaluation report. "
            "If live inference is needed, request the missing feature values in the user's language.\n\n"
            f"Artifact context:\n{context}"
        )
        if history_summary:
            prompt += f"\n\nSummary of the earlier part of this conversation:\n{history_summary}"
        return prompt

    def _confidence(self, model: Any, X: Any) -> float | None:
        if hasattr(model, "predict_proba"):
            return float(np.max(model.predict_proba(X), axis=1)[0])
        return None

    def _shap_values(self, artifact: ModelArtifact, raw_input: pd.DataFrame) -> dict[str, float]:
        if artifact.shap_explainer is None or artifact.preprocessor is None:
            return {}
        try:
            X = artifact.preprocessor.transform(raw_input)
            values = artifact.shap_explainer.shap_values(X)
            if isinstance(values, list):
                values = values[-1]
            vector = np.ravel(values[0])
            return {name: float(value) for name, value in zip(artifact.feature_names, vector)}
        except Exception:
            return {}

    def _extract_int(self, text: str, default: int) -> int:
        match = re.search(r"\b(\d+)\b", text)
        return int(match.group(1)) if match else default

    def _parse_feature_dict(self, message: str) -> dict[str, Any]:
        json_match = re.search(r"\{.*\}", message, re.DOTALL)
        if json_match:
            try:
                payload = json.loads(json_match.group(0))
                return payload if isinstance(payload, dict) else {}
            except json.JSONDecodeError:
                pass
        normalized = self._separate_colon_fields(message)
        pairs = re.findall(r"([A-Za-z_][\w ]*)\s*=\s*([^,\n]+)", message)
        pairs.extend(re.findall(r"([A-Za-z_][\w ]*)\s*:\s*([^\n]+)", normalized))
        parsed: dict[str, Any] = {}
        for key, value in pairs:
            clean_key = key.strip().strip(",").replace(" ", "_")
            clean_value = value.strip().strip(",").strip("'\"")
            parsed[clean_key] = self._coerce_value(clean_value)
        return parsed

    def _parse_what_if(self, message: str, history: list[dict[str, str]]) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if "what if" not in message.lower():
            return None
        base: dict[str, Any] = {}
        for item in reversed(history):
            if item.get("role") != "user":
                continue
            base = self._parse_feature_dict(item.get("content", ""))
            if base:
                break
        if not base:
            return None
        changes = self._parse_feature_dict(message)
        if not changes:
            match = re.search(r"([A-Za-z_][\w ]*)\s+(?:increased|decreased|changed|set|went)\s+(?:to|=)?\s*([^,\n?]+)", message, re.IGNORECASE)
            if match:
                changes = {match.group(1).strip().replace(" ", "_"): self._coerce_value(match.group(2).strip())}
        if not changes:
            return None
        changed = {**base, **changes}
        return base, changed

    def _coerce_value(self, value: str) -> Any:
        lowered = value.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        if re.fullmatch(r"\d+(?:\.\d+)?\s*(?:bhk|bedroom|bedrooms|br)", lowered):
            return value.strip()
        try:
            if "." in value:
                return float(value)
            return int(value)
        except ValueError:
            return value

    def _find_column_stats(self, artifact: ModelArtifact, requested: str) -> dict[str, Any] | None:
        requested_lower = requested.lower()
        for column, stats in artifact.training_statistics.items():
            if column.lower() == requested_lower or requested_lower in column.lower():
                return stats
        return None

    def _compact_history(self, history: list[dict[str, str]]) -> tuple[str | None, list[LLMMessage]]:
        """Returns (summary_of_older_turns, recent_messages). The summary goes into the
        system prompt so the message list always starts with a user turn."""
        clean: list[LLMMessage] = [
            {"role": item["role"], "content": item["content"]} for item in history if item.get("role") in {"user", "assistant"}
        ]
        total_chars = sum(len(item["content"]) for item in clean)
        if total_chars <= 24000:
            recent, summary = clean[-20:], None
        else:
            older = clean[:-12]
            summary = " ".join(item["content"][:240] for item in older)[-4000:]
            recent = clean[-12:]
        while recent and recent[0]["role"] != "user":
            recent = recent[1:]
        return summary, recent

    def _compact_context(self, artifact: ModelArtifact) -> dict[str, Any]:
        context = artifact.context()
        context["feature_importances"] = context.get("feature_importances", [])[:25]
        stats = context.get("training_statistics", {})
        context["training_statistics"] = dict(list(stats.items())[:50]) if isinstance(stats, dict) else stats
        context["representative_rows"] = context.get("representative_rows", [])[:5]
        return context

    def _separate_colon_fields(self, message: str) -> str:
        aliases = [
            "location",
            "locality",
            "area",
            "area type",
            "size",
            "bhk",
            "bedrooms",
            "sqft",
            "sq ft",
            "square feet",
            "total sqft",
            "total_sqft",
            "bath",
            "bathrooms",
            "balcony",
            "availability",
            "society",
        ]
        output = message
        for alias in sorted(aliases, key=len, reverse=True):
            output = re.sub(rf"(?<!^)(?<!\n)\b({re.escape(alias)})\s*:", r"\n\1:", output, flags=re.IGNORECASE)
        return output

    def _contextual_feature_dict(self, artifact: ModelArtifact, message: str, history: list[dict[str, str]]) -> dict[str, Any]:
        current = self._known_features_only(artifact, self._parse_feature_dict(message))
        if current:
            return current
        if not self._looks_like_follow_up(message):
            return {}
        for item in reversed(history):
            if item.get("role") != "user":
                continue
            candidate = self._known_features_only(artifact, self._parse_feature_dict(item.get("content", "")))
            if candidate:
                return candidate
        return {}

    def _known_features_only(self, artifact: ModelArtifact, parsed: dict[str, Any]) -> dict[str, Any]:
        """Plain-English questions often contain stray `word: text` pairs that the regex
        parser picks up. Only route to the prediction path when at least one parsed key
        maps onto a feature the model was actually trained on."""
        if not parsed:
            return {}
        canonical = self._canonicalize_feature_dict(artifact, parsed)
        known = set(artifact.training_statistics.keys())
        if any(key in known for key in canonical):
            return parsed
        return {}

    def _looks_like_follow_up(self, message: str) -> bool:
        lower = message.lower()
        return any(term in lower for term in ["price", "area", "estimate", "prediction", "predict", "worth", "decision", "should i"])

    def _prepare_feature_dict(self, artifact: ModelArtifact, feature_dict: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        canonical = self._canonicalize_feature_dict(artifact, feature_dict)
        assumptions: list[str] = []
        if artifact.preprocessor is None:
            return canonical, assumptions
        expected = list(artifact.training_statistics.keys())
        prepared = dict(canonical)
        for column in expected:
            if column in prepared:
                continue
            default = self._default_for_column(artifact, column)
            if default is not None:
                prepared[column] = default
                if default == "__unknown__":
                    assumptions.append(f"{column} was not provided, so a neutral unseen-category baseline was used")
                else:
                    assumptions.append(f"{column} was not provided, so a typical training value was used")
        return prepared, assumptions

    def _canonicalize_feature_dict(self, artifact: ModelArtifact, feature_dict: dict[str, Any]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        stats_keys = list(artifact.training_statistics.keys())
        normalized_to_key = {self._normalize_key(key): key for key in stats_keys}
        aliases = {
            "locality": "location",
            "area": "location" if "location" in stats_keys else "area_type",
            "place": "location",
            "city_area": "location",
            "sqft": "total_sqft",
            "sq_ft": "total_sqft",
            "square_feet": "total_sqft",
            "total_sqft": "total_sqft",
            "total_square_feet": "total_sqft",
            "bhk": "size",
            "bedroom": "size",
            "bedrooms": "size",
            "bathroom": "bath",
            "bathrooms": "bath",
        }
        for raw_key, value in feature_dict.items():
            normalized = self._normalize_key(str(raw_key))
            mapped = aliases.get(normalized, normalized_to_key.get(normalized))
            if mapped is None:
                mapped = self._fuzzy_key(normalized, normalized_to_key)
            if mapped is None:
                output[str(raw_key).strip().replace(" ", "_")] = value
                continue
            output[mapped] = self._coerce_feature_value(mapped, value)
        return output

    def _normalize_key(self, key: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")

    def _fuzzy_key(self, normalized: str, normalized_to_key: dict[str, str]) -> str | None:
        for candidate, original in normalized_to_key.items():
            if normalized == candidate or normalized in candidate or candidate in normalized:
                return original
        return None

    def _coerce_feature_value(self, key: str, value: Any) -> Any:
        if isinstance(value, str):
            text = value.strip()
            if key == "location" and "," in text:
                text = text.split(",", 1)[0].strip()
            if key == "size" and re.fullmatch(r"\d+(?:\.\d+)?", text):
                return f"{int(float(text))} BHK"
            if key in {"total_sqft", "bath", "balcony"}:
                numeric_match = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
                if numeric_match:
                    number = float(numeric_match.group(0))
                    return int(number) if number.is_integer() else number
            return self._coerce_value(text)
        return value

    def _default_for_column(self, artifact: ModelArtifact, column: str) -> Any | None:
        stats = artifact.training_statistics.get(column)
        if not isinstance(stats, dict):
            return None
        high_card_cols = set(getattr(artifact.preprocessor, "high_card_cols_", []) or [])
        if column in high_card_cols:
            return "__unknown__"
        if "mean" in stats and stats.get("mean") is not None:
            return round(float(stats["mean"]), 4)
        top_values = stats.get("top_values")
        if isinstance(top_values, dict) and top_values:
            return next(iter(top_values.keys()))
        return None

    def _build_prediction_payload(self, run_id: str, artifact: ModelArtifact, feature_dict: dict[str, Any]) -> dict[str, Any]:
        prepared, assumptions = self._prepare_feature_dict(artifact, feature_dict)
        prediction = self.predict(run_id, prepared)
        payload: dict[str, Any] = {
            "problem_type": artifact.problem_type.value,
            "target_column": artifact.target_column,
            "algorithm": artifact.algorithm,
            "metrics": artifact.metrics,
            "input": prepared,
            "prediction": prediction.model_dump(mode="json"),
            "assumptions": assumptions,
            "top_drivers": [self._human_feature(str(item.get("feature", ""))) for item in artifact.feature_importances[:5]],
            "domain": self._infer_domain(artifact),
        }
        if artifact.problem_type == ProblemType.regression:
            payload.update(self._regression_decision_payload(run_id, artifact, prepared, prediction, assumptions))
        elif artifact.problem_type in {ProblemType.binary_classification, ProblemType.multiclass_classification, ProblemType.text_classification}:
            payload.update(self._classification_decision_payload(artifact, prediction, assumptions))
        else:
            payload.update(
                {
                    "estimate_label": "Model Output",
                    "estimate": str(prediction.prediction),
                    "range_label": "Confidence",
                    "range": "Not available",
                    "signal": "Needs review",
                    "insight": "The model returned an output, but this problem type needs a specialized summary.",
                    "recommendation": "Review the generated report and ask for cluster profiles or metrics.",
                    "notes": self._client_notes(assumptions, prediction.out_of_distribution),
                }
            )
        return to_jsonable(payload)

    def _regression_decision_payload(
        self,
        run_id: str,
        artifact: ModelArtifact,
        prepared: dict[str, Any],
        prediction: PredictResponse,
        assumptions: list[str],
    ) -> dict[str, Any]:
        value = float(prediction.prediction)
        mae = artifact.metrics.get("mae")
        r2 = artifact.metrics.get("r2", artifact.metrics.get("validation_score"))
        target = artifact.target_column or "target"
        uncertainty = float(mae) if mae is not None else max(abs(value) * 0.12, 1.0)
        lower = max(0.0, value - uncertainty)
        upper = value + uncertainty
        dataset_signal = self._dataset_signal(run_id, artifact, prepared, value)
        return {
            "estimate_label": f"Estimated {target.replace('_', ' ').title()}",
            "estimate": self._format_business_value(artifact, target, value),
            "range_label": "Expected Range",
            "range": f"{self._format_business_value(artifact, target, lower)} - {self._format_business_value(artifact, target, upper)}",
            "reliability": self._reliability_label(r2),
            "reliability_metric": f"R2={float(r2):.3f}" if r2 is not None else None,
            "signal": dataset_signal["signal"],
            "trend": dataset_signal.get("trend"),
            "insight": dataset_signal["insight"],
            "recommendation": self._regression_recommendation(artifact, dataset_signal, prediction),
            "notes": self._client_notes(assumptions, prediction.out_of_distribution),
        }

    def _classification_decision_payload(
        self,
        artifact: ModelArtifact,
        prediction: PredictResponse,
        assumptions: list[str],
    ) -> dict[str, Any]:
        confidence_text = f"{prediction.confidence:.1%}" if prediction.confidence is not None else "not available"
        metric_value = artifact.metrics.get("f1", artifact.metrics.get("validation_score"))
        confidence = prediction.confidence or 0.0
        label = str(prediction.prediction)
        return {
            "estimate_label": "Predicted Outcome",
            "estimate": label,
            "range_label": "Confidence",
            "range": confidence_text,
            "reliability": self._reliability_label(metric_value),
            "reliability_metric": f"F1={float(metric_value):.3f}" if metric_value is not None else None,
            "signal": "High confidence" if confidence >= 0.75 else "Needs review",
            "insight": f"The model leans toward {label} for this case.",
            "recommendation": "Prioritize this case for action." if confidence >= 0.75 else "Review manually before taking action.",
            "notes": self._client_notes(assumptions, prediction.out_of_distribution),
        }

    def _driver_sentence(self, artifact: ModelArtifact) -> str:
        top = [str(item.get("feature", "")).replace("__target", "").replace("__ordinal", "").replace("__x__", " x ") for item in artifact.feature_importances[:3]]
        if not top:
            return "Key drivers were not stored for this model."
        return "Main drivers in this model: " + ", ".join(top) + "."

    def _human_feature(self, feature: str) -> str:
        return feature.replace("__target", "").replace("__ordinal", "").replace("__x__", " x ").replace("_", " ")

    def _decision_use_answer(self, artifact: ModelArtifact) -> str:
        metric_bits = []
        for key in ["r2", "f1", "accuracy", "silhouette", "mae", "rmse"]:
            if key in artifact.metrics:
                metric_bits.append(f"{key}={float(artifact.metrics[key]):.3f}")
        metric_text = ", ".join(metric_bits) if metric_bits else "no primary metric stored"
        drivers = self._driver_sentence(artifact)
        if artifact.problem_type == ProblemType.regression:
            use = "Use it to screen options, compare scenarios, and estimate likely value before deeper human review."
            caution = "Do not use it as a final quote when the deal is close to your threshold; the saved error metrics show uncertainty."
        elif artifact.problem_type in {ProblemType.binary_classification, ProblemType.multiclass_classification, ProblemType.text_classification}:
            use = "Use it to prioritize which cases need action first and to compare risk between scenarios."
            caution = "Do not automate irreversible decisions without a human review step for low-confidence or high-impact cases."
        elif artifact.problem_type == ProblemType.clustering:
            use = "Use it to understand segments/personas and decide which group needs different treatment."
            caution = "Clusters describe patterns; they do not prove cause."
        else:
            use = "Use it to summarize patterns and guide where to inspect next."
            caution = "Keep the final decision tied to the source data and business constraints."
        return "\n".join(
            [
                "Yes, this can help decision-making if you use it for the right layer of the decision.",
                f"Model evidence from the saved evaluation report: {metric_text}.",
                drivers,
                f"Best use: {use}",
                f"Guardrail: {caution}",
                "Next best question: give me a concrete scenario and I will estimate the outcome, uncertainty, and what fields matter most.",
            ]
        )

    async def _stream_decision_narrative(self, artifact: ModelArtifact, payload: dict[str, Any], message: str) -> AsyncGenerator[str, None]:
        llm = get_chat_llm()
        if llm is None:
            yield self._format_decision_payload(payload)
            return
        system_prompt = (
            "You are a client-facing ML decision assistant. Rewrite the grounded payload into a concise business answer. "
            "Do not add facts, market trends, units, metrics, or recommendations not present in the payload. "
            "Use the exact estimate, range, confidence, signal, insight, and recommendation from the payload."
        )
        messages: list[LLMMessage] = [
            {"role": "user", "content": json.dumps({"user_message": message, "grounded_payload": payload}, indent=2)}
        ]
        yielded = False
        try:
            async for text in llm.stream_chat(messages, system=system_prompt, max_tokens=700):
                yielded = True
                yield text
        except LLMError:
            # The grounded payload is the source of truth; always deliver it in full.
            if yielded:
                yield "\n\n[Provider dropped mid-answer. Complete grounded result:]\n"
            yield self._format_decision_payload(payload)

    def _format_decision_payload(self, payload: dict[str, Any]) -> str:
        lines = [
            f"{payload.get('estimate_label', 'Estimated Result')}: {payload.get('estimate', 'Not available')}",
            f"{payload.get('range_label', 'Range')}: {payload.get('range', 'Not available')}",
        ]
        if payload.get("trend"):
            lines.append(f"Market/Data Trend: {payload['trend']}")
        if payload.get("reliability"):
            metric = f" ({payload['reliability_metric']})" if payload.get("reliability_metric") else ""
            lines.append(f"Confidence: {payload['reliability']}{metric}")
        if payload.get("signal"):
            lines.append(f"Signal: {payload['signal']}")
        if payload.get("insight"):
            lines.extend(["", "Insight:", str(payload["insight"])])
        if payload.get("recommendation"):
            lines.extend(["", "Recommendation:", str(payload["recommendation"])])
        notes = payload.get("notes") or []
        if notes:
            lines.extend(["", "Things to verify:"])
            lines.extend(f"- {note}" for note in notes[:5])
        return "\n".join(lines)

    def _infer_domain(self, artifact: ModelArtifact) -> str:
        fields = {key.lower() for key in artifact.training_statistics.keys()}
        target = (artifact.target_column or "").lower()
        if {"location", "size", "total_sqft"}.issubset(fields) and "price" in target:
            return "indian_real_estate"
        if any(term in target for term in ["price", "cost", "amount"]):
            return "pricing"
        if "churn" in target:
            return "customer_retention"
        if "fraud" in target:
            return "fraud_risk"
        if artifact.problem_type == ProblemType.clustering:
            return "segmentation"
        return "general"

    def _format_business_value(self, artifact: ModelArtifact, target: str, value: float) -> str:
        if self._infer_domain(artifact) == "indian_real_estate":
            return self._format_indian_real_estate_price(value)
        if any(term in target.lower() for term in ["price", "cost", "amount", "revenue", "sales", "income", "profit"]):
            return f"{value:,.2f}"
        return f"{value:,.2f}" if abs(value) >= 1000 else f"{value:.2f}"

    def _format_indian_real_estate_price(self, value: float) -> str:
        # Bengaluru housing datasets commonly store price in lakhs.
        if value >= 100:
            return f"Rs {value / 100:.2f} Crore"
        return f"Rs {value:.2f} Lakh"

    def _dataset_signal(self, run_id: str, artifact: ModelArtifact, prepared: dict[str, Any], prediction_value: float) -> dict[str, str]:
        domain = self._infer_domain(artifact)
        trend = self._trend_from_fields(artifact)
        if domain == "indian_real_estate":
            location = prepared.get("location")
            size = prepared.get("size")
            sqft = prepared.get("total_sqft")
            context = ", ".join(str(item) for item in [size, f"{sqft} sqft" if sqft else None, location] if item)
            return {
                "signal": "Good screening candidate" if artifact.metrics.get("r2", 0.0) >= 0.70 else "Needs local validation",
                "insight": f"For {context}, the model estimate can be used as a benchmark for shortlist comparison or negotiation.",
                "trend": trend,
            }
        if artifact.problem_type == ProblemType.regression:
            return {
                "signal": "Useful estimate" if artifact.metrics.get("r2", 0.0) >= 0.65 else "Use with caution",
                "insight": "The model gives a directional estimate for comparing scenarios and planning next steps.",
                "trend": trend,
            }
        return {"signal": "Model output ready", "insight": "Use this output as decision support.", "trend": trend}

    def _trend_from_fields(self, artifact: ModelArtifact) -> str:
        temporal_names = ["date", "month", "year", "time", "timestamp"]
        if any(any(token in key.lower() for token in temporal_names) for key in artifact.training_statistics):
            return "Trend needs a time-based comparison; this artifact does not store a reliable trend line yet"
        return "Not measured in the uploaded dataset"

    def _regression_recommendation(self, artifact: ModelArtifact, dataset_signal: dict[str, str], prediction: PredictResponse) -> str:
        reliable = artifact.metrics.get("r2", 0.0) >= 0.70
        if self._infer_domain(artifact) == "indian_real_estate":
            if reliable and not prediction.out_of_distribution:
                return "Good option for further investment review. Compare the seller quote against this range before negotiating."
            return "Do not decide only from this estimate. Verify local comparables, exact society, floor, amenities, and legal details."
        if reliable and not prediction.out_of_distribution:
            return "Use this estimate to shortlist or prioritize the next business action."
        return "Use as a rough signal and collect more complete inputs before making a high-impact decision."

    def _client_notes(self, assumptions: list[str], warnings: list[str]) -> list[str]:
        notes: list[str] = []
        if assumptions:
            notes.append("Some missing inputs were filled from training defaults.")
        notes.extend(warnings)
        return notes

    def _reliability_label(self, score: float | None) -> str:
        if score is None:
            return "Not available"
        score = float(score)
        if score >= 0.85:
            return "Strong"
        if score >= 0.70:
            return "Good"
        if score >= 0.55:
            return "Moderate"
        return "Low"
