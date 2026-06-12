from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_classification, make_regression

ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from ml_factory.agents.chatbot import ArtifactChatbot
from ml_factory.agents.data_processing import DataProcessingAgent
from ml_factory.agents.evaluation import EvaluationAgent
from ml_factory.agents.feature_engineering import FeatureEngineeringAgent
from ml_factory.agents.nlp import NLPAgent
from ml_factory.agents.supervised_training import SupervisedTrainingAgent
from ml_factory.agents.unsupervised_training import UnsupervisedTrainingAgent
from ml_factory.common.artifacts import ArtifactStore
from ml_factory.common.registry import ExperimentRegistry
from ml_factory.common.schemas import EvaluationRequest, PipelineRequest, ProblemType

OUTPUT_DIR = ROOT / "runtime" / "benchmarks"
DATASET_DIR = OUTPUT_DIR / "datasets"
REPORT_PATH = OUTPUT_DIR / "DATASET_BENCHMARK_REPORT.md"


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    problem_statement: str
    target_column: str | None
    expected_type: ProblemType
    generator: Callable[[Path], tuple[Path, dict[str, Any]]]


def binary_dataset(path: Path) -> tuple[Path, dict[str, Any]]:
    X, y = make_classification(
        n_samples=220,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        weights=[0.72, 0.28],
        random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"num_{i}" for i in range(X.shape[1])])
    df["customer_id"] = range(1000, 1000 + len(df))
    df["region"] = np.where(df["num_0"] > 0, "north", "south")
    df["income_band"] = np.where(df["num_1"] > 0, "50000-70000", "30000-50000")
    df.loc[df.sample(frac=0.05, random_state=1).index, "num_2"] = np.nan
    df["churn"] = y
    df.to_csv(path, index=False)
    sample = df.drop(columns=["churn", "customer_id"]).iloc[0].to_dict()
    return path, {"prediction_input": sample}


def regression_dataset(path: Path) -> tuple[Path, dict[str, Any]]:
    X, y = make_regression(n_samples=240, n_features=7, n_informative=5, noise=18.0, random_state=7)
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    df["property_type"] = np.where(df["feature_0"] > 0, "house", "condo")
    df["sqft_range"] = np.where(df["feature_1"] > 0, "1500-2000", "900-1200")
    df["price"] = y + 250000
    df.to_csv(path, index=False)
    sample = df.drop(columns=["price"]).iloc[0].to_dict()
    return path, {"prediction_input": sample}


def clustering_dataset(path: Path) -> tuple[Path, dict[str, Any]]:
    X, _ = make_blobs(n_samples=260, centers=4, n_features=6, cluster_std=1.2, random_state=4)
    df = pd.DataFrame(X, columns=[f"behavior_{i}" for i in range(X.shape[1])])
    df["channel"] = np.where(df["behavior_0"] > df["behavior_0"].median(), "digital", "store")
    df.to_csv(path, index=False)
    return path, {}


def nlp_dataset(path: Path) -> tuple[Path, dict[str, Any]]:
    positive = [
        "great product fast delivery loved the experience",
        "excellent support and fantastic quality",
        "happy with the service and easy setup",
        "amazing value and very reliable",
    ]
    negative = [
        "bad experience slow delivery and poor support",
        "terrible quality not worth the price",
        "unhappy with the service and confusing setup",
        "broken item and disappointing response",
    ]
    rows = []
    for i in range(80):
        rows.append({"review": f"{positive[i % len(positive)]} purchase {i}", "sentiment": "positive"})
        rows.append({"review": f"{negative[i % len(negative)]} ticket {i}", "sentiment": "negative"})
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=3)
    df.to_csv(path, index=False)
    return path, {"prediction_input": {"review": "excellent quality and fast support"}}


def timed(label: str, timings: dict[str, float], func: Callable[[], Any]) -> Any:
    start = time.perf_counter()
    try:
        return func()
    finally:
        timings[label] = round(time.perf_counter() - start, 4)


def run_case(case: BenchmarkCase, base_store: ArtifactStore, registry: ExperimentRegistry) -> dict[str, Any]:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    dataset_path, extra = case.generator(DATASET_DIR / f"{case.name}.csv")
    timings: dict[str, float] = {}
    run_id = f"bench_{case.name}"
    store = base_store

    data_agent = DataProcessingAgent(store)
    feature_agent = FeatureEngineeringAgent(store)
    evaluator = EvaluationAgent()

    data = timed(
        "data_processing_seconds",
        timings,
        lambda: data_agent.process(
            PipelineRequest(
                run_id=run_id,
                dataset_path=dataset_path,
                problem_statement=case.problem_statement,
                target_column=case.target_column,
            )
        ),
    )

    if case.expected_type in {ProblemType.text_classification, ProblemType.topic_modeling}:
        training = timed(
            "nlp_training_seconds",
            timings,
            lambda: NLPAgent(store).train(
                run_id=run_id,
                processed_path=data.processed_path,
                text_column=None,
                target_column=data.target_column,
                problem_type=case.expected_type,
                dataset_hash=data.dataset_hash,
                quality_report=data.quality_report.model_dump(mode="json"),
            ),
        )
    else:
        features = timed(
            "feature_engineering_seconds",
            timings,
            lambda: feature_agent.engineer(run_id, data.processed_path, case.expected_type, data.target_column),
        )
        if case.expected_type == ProblemType.clustering:
            training = timed(
                "unsupervised_training_seconds",
                timings,
                lambda: UnsupervisedTrainingAgent(store).train(
                    run_id=run_id,
                    features_path=features.features_path,
                    metadata_path=features.metadata_path,
                    dataset_hash=data.dataset_hash,
                    quality_report=data.quality_report.model_dump(mode="json"),
                ),
            )
        else:
            training = timed(
                "supervised_training_seconds",
                timings,
                lambda: SupervisedTrainingAgent(store, hpo_trials=6).train(
                    run_id=run_id,
                    features_path=features.features_path,
                    target_path=features.target_path,
                    metadata_path=features.metadata_path,
                    problem_type=case.expected_type,
                    dataset_hash=data.dataset_hash,
                    target_column=data.target_column,
                    quality_report=data.quality_report.model_dump(mode="json"),
                ),
            )

    evaluation = timed(
        "evaluation_seconds",
        timings,
        lambda: evaluator.evaluate(
            EvaluationRequest(
                run_id=run_id,
                artifact_path=training.artifact_path,
                problem_type=training.problem_type,
                metrics=training.metrics,
                diagnostics=training.diagnostics,
                quality_report=data.quality_report,
            )
        ),
    )
    registry.record_run(
        run_id=run_id,
        dataset_hash=data.dataset_hash,
        problem_type=training.problem_type.value,
        algorithm=training.algorithm,
        hyperparameters=training.hyperparameters,
        metrics=training.metrics,
        artifact_path=training.artifact_path,
    )

    chatbot = ArtifactChatbot(store=store, registry=registry)
    chat_timings: dict[str, float] = {}
    prediction_sample = extra.get("prediction_input")
    prediction_payload: dict[str, Any] | None = None
    if prediction_sample:
        prediction_payload = timed("chat_predict_seconds", chat_timings, lambda: chatbot.predict(run_id, prediction_sample)).model_dump(mode="json")
    explanation_payload = timed("chat_explain_seconds", chat_timings, lambda: chatbot.explain(run_id)[:5])

    return {
        "case": case.name,
        "dataset_path": str(dataset_path),
        "problem_type": training.problem_type.value,
        "algorithm": training.algorithm,
        "verdict": evaluation.verdict.value,
        "primary_metric": evaluation.primary_metric,
        "primary_score": round(evaluation.primary_score, 4),
        "threshold": evaluation.threshold,
        "data_health_score": data.quality_report.score,
        "rows_after_processing": data.rows_after,
        "columns_after_processing": data.columns_after,
        "metrics": training.metrics,
        "timings": {**timings, **chat_timings, "total_seconds": round(sum(timings.values()), 4)},
        "prediction_probe": prediction_payload,
        "top_explain_probe": explanation_payload,
        "recommendations": data.quality_report.recommendations,
    }


def write_report(results: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# ML Factory Dataset Benchmark Report",
        "",
        f"Generated at: {pd.Timestamp.utcnow().isoformat()}",
        "",
        "## Summary",
        "",
        "| Dataset | Type | Algorithm | Verdict | Primary score | Threshold | Total seconds | Chat predict seconds |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            "| {case} | {problem_type} | {algorithm} | {verdict} | {primary_score:.4f} | {threshold:.4f} | {total:.4f} | {chat:.4f} |".format(
                case=result["case"],
                problem_type=result["problem_type"],
                algorithm=result["algorithm"],
                verdict=result["verdict"],
                primary_score=result["primary_score"],
                threshold=result["threshold"],
                total=result["timings"]["total_seconds"],
                chat=result["timings"].get("chat_predict_seconds", 0.0),
            )
        )
    lines.extend(["", "## Detailed Results", ""])
    for result in results:
        lines.extend(
            [
                f"### {result['case']}",
                "",
                f"- Dataset: `{result['dataset_path']}`",
                f"- Processed shape: {result['rows_after_processing']} rows x {result['columns_after_processing']} columns",
                f"- Data health score: {result['data_health_score']}",
                f"- Model: {result['algorithm']}",
                f"- Verdict: {result['verdict']} ({result['primary_metric']}={result['primary_score']}, threshold={result['threshold']})",
                f"- Timings: `{json.dumps(result['timings'])}`",
                f"- Metrics: `{json.dumps(result['metrics'])}`",
                f"- Chat prediction probe: `{json.dumps(result['prediction_probe'])}`",
                f"- Top explanation probe: `{json.dumps(result['top_explain_probe'])}`",
                "- Data recommendations:",
                *[f"  - {item}" for item in result["recommendations"]],
                "",
            ]
        )
    lines.extend(
        [
            "## Efficiency Assessment",
            "",
            "- Chat inference is expected to be sub-second for cached artifacts because the pkl is loaded once per run and reused until the artifact mtime changes.",
            "- Supervised benchmark runs use a six-trial smoke budget to validate model-family behavior quickly; production keeps the configured 40-trial budget.",
            "- Wide feature matrices are capped before correlation pruning to avoid quadratic correlation cost.",
            "- Model-family failures are isolated so one optional estimator failure does not fail the whole supervised agent.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    (OUTPUT_DIR / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(OUTPUT_DIR / "artifacts")
    registry = ExperimentRegistry(OUTPUT_DIR / "experiments.sqlite3")
    cases = [
        BenchmarkCase("binary_churn", "predict which customers will churn next month", "churn", ProblemType.binary_classification, binary_dataset),
        BenchmarkCase("house_price", "predict price for the property", "price", ProblemType.regression, regression_dataset),
        BenchmarkCase("customer_segments", "segment customers into behavioral clusters", None, ProblemType.clustering, clustering_dataset),
        BenchmarkCase("review_sentiment", "classify review sentiment using text", "sentiment", ProblemType.text_classification, nlp_dataset),
    ]
    results: list[dict[str, Any]] = []
    for case in cases:
        print(f"Running {case.name}...")
        results.append(run_case(case, store, registry))
    write_report(results)
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
