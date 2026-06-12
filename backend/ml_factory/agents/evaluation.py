from __future__ import annotations

from typing import Any

from ml_factory.common.schemas import DataQualityReport, EvaluationRequest, EvaluationResponse, ProblemType, Verdict


class EvaluationAgent:
    def evaluate(self, request: EvaluationRequest) -> EvaluationResponse:
        metric_name, score = self._primary_metric(request.problem_type, request.metrics)
        threshold = self._threshold(request.problem_type, request.quality_report, request.metrics)
        passed = score >= threshold
        feedback = self._feedback(request, metric_name, score, threshold)
        if passed:
            verdict = Verdict.passed
            message = f"{metric_name}={score:.3f} meets adaptive threshold {threshold:.3f}."
        elif request.rework_attempt >= 5 or feedback.get("diagnosis") in {"insufficient_signal", "terminal_data_quality"}:
            verdict = Verdict.fail_terminal
            message = f"{metric_name}={score:.3f} is below threshold {threshold:.3f}; terminal failure after diagnostics."
        else:
            verdict = Verdict.failed
            message = f"{metric_name}={score:.3f} is below threshold {threshold:.3f}; rework requested."
        return EvaluationResponse(
            run_id=request.run_id,
            verdict=verdict,
            passed=passed,
            threshold=threshold,
            primary_metric=metric_name,
            primary_score=score,
            feedback=feedback,
            message=message,
        )

    def _primary_metric(self, problem_type: ProblemType, metrics: dict[str, float]) -> tuple[str, float]:
        if problem_type == ProblemType.regression:
            return "r2", float(metrics.get("r2", metrics.get("validation_score", 0.0)))
        if problem_type == ProblemType.clustering:
            return "silhouette", float(metrics.get("silhouette", 0.0))
        if problem_type == ProblemType.topic_modeling:
            return "topic_count", float(metrics.get("topic_count", 0.0))
        return "f1", float(metrics.get("f1", metrics.get("validation_score", 0.0)))

    def _threshold(self, problem_type: ProblemType, quality_report: DataQualityReport | None, metrics: dict[str, float]) -> float:
        if problem_type == ProblemType.regression:
            base = 0.65
        elif problem_type == ProblemType.clustering:
            base = 0.25
        elif problem_type == ProblemType.topic_modeling:
            return 2.0
        else:
            base = 0.75
        if quality_report is None:
            return base
        difficulty_discount = 0.0
        if quality_report.score < 70:
            difficulty_discount += 0.08
        if quality_report.class_imbalance_ratio is not None and quality_report.class_imbalance_ratio < 0.25:
            difficulty_discount += 0.05
        elif quality_report.class_imbalance_ratio is not None and quality_report.class_imbalance_ratio < 0.40:
            difficulty_discount += 0.04
        missing_mean = sum(quality_report.missing_pct_by_column.values()) / max(1, len(quality_report.missing_pct_by_column))
        if missing_mean > 20:
            difficulty_discount += 0.04
        return round(max(0.15, base - difficulty_discount), 3)

    def _feedback(self, request: EvaluationRequest, metric_name: str, score: float, threshold: float) -> dict[str, Any]:
        diagnostics = request.diagnostics or {}
        quality = request.quality_report
        if quality and quality.score < 35:
            return {"diagnosis": "terminal_data_quality", "recommendation": "Fix missingness, outliers, or class balance before retraining."}
        if diagnostics.get("overfit"):
            return {
                "diagnosis": "overfit",
                "overfit": True,
                "recommendation": "Constrain model depth, increase min_samples_leaf, and prefer stronger regularization.",
            }
        if diagnostics.get("underfit"):
            return {
                "diagnosis": "underfit",
                "underfit": True,
                "recommendation": "Try richer nonlinear models, interactions, and wider hyperparameter ranges.",
            }
        if request.problem_type == ProblemType.clustering and score < threshold:
            return {
                "diagnosis": "low_cluster_separation",
                "recommendation": "Clusters are weakly separated; add more discriminative features or segment by a narrower population.",
            }
        if quality and quality.class_imbalance_ratio is not None and quality.class_imbalance_ratio < 0.2:
            return {
                "diagnosis": "class_imbalance",
                "recommendation": "Collect more minority-class examples or review label quality.",
            }
        if score < threshold * 0.55:
            return {
                "diagnosis": "insufficient_signal",
                "recommendation": f"{metric_name} is far below target; current features may not explain the target.",
            }
        return {"diagnosis": "general_rework", "recommendation": "Retry with adjusted model search and existing engineered features."}
