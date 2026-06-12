# ML Factory Complete Project Report

Generated: 2026-05-12  
Project root: `D:\ML-Agent-Factory`

> **Historical snapshot.** This report describes the system as of 2026-05-12 and is kept as the build log. It predates several major changes — read `docs/ML_FACTORY_GUIDE.md` for the current end-to-end picture. Superseded points in this file:
>
> - **LLM integration is now OpenRouter**, not Anthropic. `ML_FACTORY_ANTHROPIC_API_KEY` no longer exists; the chatbot runs on a free-model fallback chain with retries and circuit breakers (`backend/ml_factory/llm/`, key: `ML_FACTORY_OPENROUTER_API_KEY`).
> - **Live observability was added** (`backend/ml_factory/observability/`): real agent states, IAC correlation tracing, token accounting, SSE telemetry stream, and a UI dashboard.
> - **An agent evaluation framework was added** (`backend/ml_factory/evaluation/`): every run is auto-scored on task completion, execution accuracy, semantic alignment (LLM-as-Judge), latency, and cost efficiency.
> - `POST /runs` now **rejects duplicate in-progress submissions** with 409.
> - The start script now **requires `backend\.venv`**; the stack is pinned to pandas 3.x / sklearn 1.9 (`requirements.lock.txt`).
> - The test suite has grown from 6 to 38 tests.
> - The other reports this file says it consolidates (engineering, performance, chatbot, progress/timeout) have been removed; this file is the surviving consolidation.

## 1. Executive Summary

ML Factory is a local multi-agent AutoML system built from scratch. Its core promise is:

> Upload CSV data, describe the ML problem in plain English, and receive a trained, evaluated, downloadable model artifact plus a decision-oriented chatbot.

The system now includes:

- FastAPI microservices for specialized ML agents.
- LangGraph orchestration with conditional routing and rework loops.
- Data cleaning, feature engineering, model training, evaluation, reporting, and registry.
- React UI with upload flow, live progress, quality scorecards, charts, artifact download, and chatbot.
- Self-describing `model.pkl` artifacts.
- Decision-assistant chatbot grounded in the trained artifact.
- Dataset benchmarks across classification, regression, clustering, and NLP.
- Progress/ETA/trial-bar visualization during training.

The current implementation is a local development system, not a public cloud deployment. It runs on localhost ports and can also be accessed on the local network when Vite is started with `--host 0.0.0.0`.

## 2. Current Architecture

### 2.1 Services

| Service | Port | Purpose |
| --- | ---: | --- |
| Orchestrator | 8100 | Main API, upload endpoint, LangGraph state machine, SSE progress, registry, reports, chatbot API |
| Data Processing Agent | 8101 | CSV cleaning, target detection, data quality report |
| Feature Engineering Agent | 8102 | Encoding, scaling, interaction features, feature pruning |
| Supervised Training Agent | 8103 | Classification/regression model training with HPO and imbalance handling |
| Unsupervised Training Agent | 8104 | Clustering with KMeans, DBSCAN, Agglomerative, PCA |
| Evaluation Agent | 8105 | Adaptive thresholds, pass/fail verdict, feedback for rework |
| NLP Agent | 8106 | Text classification and topic modeling |
| React UI | 3100 | User interface |

### 2.2 Main Runtime Flow

```text
classify
  -> data_processing
  -> feature_engineering or nlp_processing
  -> train_supervised / train_unsupervised / train_nlp
  -> evaluate
  -> rework loop if needed
  -> finalize
```

### 2.3 Key Backend Packages

| Path | Responsibility |
| --- | --- |
| `backend/ml_factory/common/schemas.py` | Pydantic request/response models |
| `backend/ml_factory/common/artifacts.py` | Self-describing model artifact storage |
| `backend/ml_factory/common/registry.py` | SQLite experiment registry |
| `backend/ml_factory/common/http.py` | Async HTTP client with retry/backoff |
| `backend/ml_factory/common/problem_classifier.py` | Keyword-first problem type classification |
| `backend/ml_factory/orchestration/runtime.py` | LangGraph orchestration and SSE events |
| `backend/ml_factory/agents/*.py` | Core agent implementations |
| `backend/services/*/main.py` | FastAPI service entrypoints |

## 3. Step-by-Step Build History

## Step 1: Shared Backend Contracts and Persistence

### What Was Built

Implemented the common backend foundation:

- `backend/ml_factory/common/schemas.py`
- `backend/ml_factory/common/config.py`
- `backend/ml_factory/common/logging.py`
- `backend/ml_factory/common/http.py`
- `backend/ml_factory/common/artifacts.py`
- `backend/ml_factory/common/registry.py`
- `backend/ml_factory/common/utils.py`
- `backend/ml_factory/common/problem_classifier.py`

### Why This Was Needed

The system uses multiple independently running agents. Without shared schemas and artifact contracts, each service could interpret payloads differently, which would make the pipeline fragile.

### How It Works

- All services import shared Pydantic schemas.
- Inter-service calls use async `httpx` with retries.
- Every training run saves a run-scoped artifact directory.
- Every final model is saved as a self-describing `model.pkl`.
- SQLite stores experiment metadata.

### What This Enables

- Consistent service communication.
- Historical model downloads.
- Artifact-grounded chatbot.
- Registry comparison.
- Reproducible model inference.

### Risks Remaining

- Pickle files are trusted local artifacts; production should add artifact signing.
- SQLite is fine locally but should be replaced or wrapped for distributed production.

## Step 2: Data Processing Agent

### Files

- `backend/ml_factory/agents/data_processing.py`
- `backend/ml_factory/agents/data_quality.py`
- `backend/services/data_processing/main.py`

### Features Implemented

- Removes duplicate rows.
- Handles infinite values.
- Drops columns with more than 80% missing values.
- Detects and removes likely identifier columns.
- Detects target column using problem statement and heuristics.
- Drops rows with missing target values.
- Median imputation for small numeric gaps.
- KNN imputation for larger numeric gaps.
- Mode fill for categorical missing values.
- IQR clipping for outliers.
- Data quality report generation.

### Data Quality Report

Includes:

- Missing percentage per column.
- Outlier percentage per numeric column.
- Class imbalance ratio.
- High-correlation pairs.
- Data health score from 0 to 100.
- Plain-English recommendations.

### Why This Matters

Most user CSV files are messy. This step prevents downstream training failures caused by IDs, missing values, infinite values, duplicated rows, and extreme outliers.

## Step 3: Feature Engineering Agent

### Files

- `backend/ml_factory/agents/feature_engineering.py`
- `backend/services/feature_engineering/main.py`

### Features Implemented

- Numeric-looking string rescue.
- Range parsing such as `1000-1500` to midpoint.
- One-hot encoding for low-cardinality categoricals.
- Ordinal encoding for medium-cardinality categoricals.
- Smoothed target encoding for high-cardinality categoricals.
- Interaction feature generation from high-variance columns.
- Near-zero variance feature removal.
- Highly correlated feature removal.
- Standard scaling.
- Saved `preprocessor.pkl`.
- Saved transformed `features.parquet`.
- Saved `target.parquet`.
- Saved `feature_metadata.json`.

### Why This Matters

The same transformation must be used during training and chatbot inference. A reusable sklearn-style preprocessor prevents training/inference mismatch.

### Important Limitation

Target encoding is currently fit before validation split. A production version should use fold-aware target encoding to reduce leakage risk.

## Step 4: Auto Data Joiner

### File

- `backend/ml_factory/agents/data_joiner.py`

### Features Implemented

- Supports multiple CSV upload.
- Detects likely join keys by:
  - matching column names
  - value overlap
- Executes conservative left joins.

### Why This Matters

Business data often comes as multiple CSV exports. This allows enrichment before processing.

### Remaining Work

- Add UI approval for proposed joins.
- Add join cardinality diagnostics.
- Detect one-to-many join explosions.

## Step 5: Drift Monitor

### File

- `backend/ml_factory/agents/drift.py`

### Features Implemented

- KS statistic for numeric distribution shift.
- PSI calculation.
- Per-feature drift warning.
- Overall drift score.
- Retraining recommendation.

### Current Limitation

The current drift endpoint compares against representative rows in the artifact. Production should persist distribution sketches from the full training dataset.

## Step 6: Auto Report Generator

### File

- `backend/ml_factory/agents/reporting.py`

### Features Implemented

Generates an HTML report containing:

- Executive summary.
- Model card.
- Metrics.
- Data quality section.
- Feature importances.
- Cluster profiles if available.
- Recommended next steps.

### Current Limitation

The report is HTML-first. PDF export should be added later through Playwright, WeasyPrint, or a similar renderer.

## Step 7: Supervised Training Agent

### Files

- `backend/ml_factory/agents/supervised_training.py`
- `backend/services/supervised_training/main.py`

### Supported Problem Types

- Binary classification.
- Multiclass classification.
- Regression.

### Model Families

Classification:

- Logistic Regression.
- RandomForestClassifier.
- GradientBoostingClassifier.
- XGBoost classifier if installed.
- LightGBM classifier if installed.

Regression:

- Ridge.
- Lasso.
- RandomForestRegressor.
- GradientBoostingRegressor.
- XGBoost regressor if installed.
- LightGBM regressor if installed.

### Features Implemented

- Optuna hyperparameter optimization.
- Train/validation split.
- Stratified split when safe.
- Label encoding for classification targets.
- SMOTE for class imbalance when minority/majority ratio is below 0.40 and minority class has enough samples.
- Overfit detection when train-validation gap is greater than 0.12.
- Underfit detection when train score is below 0.40.
- Best non-overfit model selection.
- Feature importance extraction.
- SHAP explainer creation when SHAP is installed and compatible.
- Confidence projection data for classification.
- Self-describing model artifact creation.

### Efficiency Improvements Added Later

- Small HPO budgets now stay small.
- Optional model-family failures are isolated.
- Optuna logging noise is reduced.

### Current Limitations

- HPO is synchronous and can be slow on larger datasets.
- SHAP can be expensive.
- Trial-level true callbacks are not yet streamed directly from the trainer; the UI currently shows estimated HPO trial progress from orchestrator heartbeats.

## Step 8: Unsupervised Training Agent

### Files

- `backend/ml_factory/agents/unsupervised_training.py`
- `backend/services/unsupervised_training/main.py`

### Algorithms

- KMeans for k=2 to 10.
- DBSCAN over an eps grid.
- Agglomerative clustering for k=2 to 7.

### Features Implemented

- PCA if feature count exceeds 30.
- Silhouette score selection.
- Cluster labels stored in artifact.
- PCA transformer stored if used.
- Cluster profiles generated.
- Agglomerative labels stored because Agglomerative has no `.predict()`.

### Cluster Profiling

For each cluster:

- Computes size.
- Computes per-cluster means.
- Identifies top differentiating features.
- Generates a plain-English cluster summary.

## Step 9: NLP Agent

### Files

- `backend/ml_factory/agents/nlp.py`
- `backend/services/nlp/main.py`

### Features Implemented

- Text column detection.
- TF-IDF + Logistic Regression.
- TF-IDF + Naive Bayes.
- LDA topic modeling.
- Text classification metrics.
- Topic summaries.

### Triggering

The NLP path is selected when the problem statement includes words like:

- sentiment
- review
- text
- NLP
- topic

## Step 10: Evaluation Agent

### Files

- `backend/ml_factory/agents/evaluation.py`
- `backend/services/evaluation/main.py`

### Features Implemented

- Problem-specific primary metrics:
  - F1 for classification.
  - R2 for regression.
  - Silhouette for clustering.
  - Topic count for topic modeling.
- Adaptive thresholds:
  - Classification base threshold: 0.75.
  - Regression base threshold: 0.65.
  - Clustering base threshold: 0.25.
- Difficulty adjustments based on:
  - data quality score
  - class imbalance
  - missingness
- Verdicts:
  - `pass`
  - `fail`
  - `fail_terminal`
- Structured diagnostic feedback:
  - overfit
  - underfit
  - class imbalance
  - low cluster separation
  - insufficient signal
  - terminal data quality

### Why This Matters

This makes the rework loop targeted rather than blindly retrying training.

## Step 11: Orchestrator and State Machine

### Files

- `backend/ml_factory/orchestration/runtime.py`
- `backend/services/orchestrator/main.py`

### Features Implemented

- Main upload API.
- Multi-CSV save and optional join.
- LangGraph `StateGraph`.
- Problem classification.
- Agent routing.
- Rework loop.
- Finalization.
- SSE progress streaming.
- Registry endpoints.
- Artifact download endpoint.
- Report serving endpoint.
- Chatbot endpoint.
- Prediction endpoint.
- Drift endpoint.

### Main API Endpoints

| Endpoint | Purpose |
| --- | --- |
| `POST /runs` | Start pipeline |
| `GET /runs/{run_id}/events` | SSE pipeline events |
| `GET /runs/{run_id}` | Get run result |
| `GET /registry` | List experiment runs |
| `POST /registry/{run_id}/production` | Mark run as production |
| `GET /artifacts/{run_id}/download` | Download pkl |
| `GET /reports/{run_id}` | Open HTML report |
| `POST /chat` | Chat with artifact |
| `POST /predict` | Live prediction |
| `GET /explain/{run_id}` | Feature importances |
| `GET /cluster/{run_id}/{cluster_id}` | Cluster profile |
| `GET /data-stats/{run_id}/{column_name}` | Training column stats |
| `POST /drift/{run_id}` | Drift check |

### Important Fix Added Later

The orchestrator HTTP client timeout was increased from 180 seconds to 900 seconds after a Bengaluru housing run completed in the trainer but timed out in the orchestrator.

## Step 12: React UI

### Files

- `frontend/src/main.jsx`
- `frontend/src/styles.css`
- `frontend/package.json`
- `frontend/tailwind.config.js`
- `frontend/postcss.config.js`

### Features Implemented

- CSV upload.
- Multiple CSV upload.
- Plain-English problem statement.
- Optional target column input.
- Live pipeline graph.
- Data quality card.
- Model report card.
- Feature importance chart.
- Cluster profile cards.
- Split-panel decision assistant chatbot.
- Experiment registry table.
- Report and artifact links.
- Error handling for backend and SSE failures.

### UI Design Philosophy

The UI is an operational ML tool, not a landing page. It prioritizes:

- scanability
- status visibility
- clear controls
- dense but readable information
- confidence that background work is progressing

## Step 13: Streaming Pipeline Progress and Trial Bars

### Files

- `backend/ml_factory/orchestration/runtime.py`
- `frontend/src/main.jsx`
- `frontend/src/styles.css`

### Features Implemented

New SSE event:

```text
node_progress
```

The UI now shows:

- Current phase.
- Elapsed time.
- ETA.
- Phase progress percentage.
- Current unit / total units.
- Rework pass.
- Epoch-style training bars.

### Important Note

The system trains classical tabular ML models, not neural networks. Therefore the visual bars are technically HPO/model-selection trials, not neural-network epochs.

They are shown in an epoch-style UI because that is what users expect: visible progress during training.

### Why This Was Added

Users felt the system was stuck during long training. The progress console and trial bars make long background work visible.

## Step 14: Chatbot Decision Assistant

### File

- `backend/ml_factory/agents/chatbot.py`

### Original Problem

The chatbot initially answered like this:

```text
Estimated price: 127.67 in the same unit as the training price column.
I am not inventing currency...
Assumptions used...
```

This was technically safe but not client-friendly.

### New Architecture

The chatbot now follows a model-tool/RAG-like architecture:

1. User asks in natural language.
2. Chatbot extracts the scenario.
3. Chatbot maps user words to model fields.
4. Chatbot calls the trained model artifact.
5. Chatbot retrieves artifact context:
   - metrics
   - feature importances
   - training stats
   - assumptions
   - out-of-distribution warnings
6. Chatbot builds a grounded decision payload.
7. If an LLM key is configured, the LLM can rewrite the grounded payload.
8. If no LLM key exists, deterministic formatting still returns a client-ready answer.

### Natural Input Handling

The chatbot understands:

```text
3 BHK, 1500 sqft in Whitefield
Location: Whitefield, Bengaluru Size: 3 BHK Sqft: 1500
income=72000, tenure=3, age=35
```

### Field Mapping

| Client wording | Model field |
| --- | --- |
| Location, locality, area | `location` |
| Sqft, sq ft, square feet | `total_sqft` |
| BHK, bedrooms | `size` |
| bathrooms | `bath` |

### Client-Friendly Output

For real-estate regression:

```text
Estimated Price: Rs 1.01 Crore
Expected Range: Rs 73.86 Lakh - Rs 1.28 Crore
Market/Data Trend: Not measured in the uploaded dataset
Confidence: Good (R2=0.773)
Signal: Good screening candidate

Insight:
For 3 BHK, 1500 sqft, Whitefield, the model estimate can be used as a benchmark for shortlist comparison or negotiation.

Recommendation:
Good option for further investment review. Compare the seller quote against this range before negotiating.
```

### Domain Awareness

The bot does not force real-estate wording onto every dataset.

Current inferred domains include:

- Indian real estate.
- Pricing.
- Customer retention.
- Fraud risk.
- Segmentation.
- General.

### LLM Integration

The system supports Anthropic through:

```text
ML_FACTORY_ANTHROPIC_API_KEY
ML_FACTORY_ANTHROPIC_MODEL
```

The LLM layer is constrained:

- It may polish language.
- It must not invent metrics.
- It must not invent prices.
- It must not invent trends.
- It must not add recommendations outside the grounded payload.

### Remaining Chatbot Work

- Add provider abstraction for OpenAI, Anthropic, local Ollama, etc.
- Store full training-data aggregates.
- Add optional live external APIs for market comparables.
- Add calibrated prediction intervals.
- Add a schema-aware form for required model fields.

## Step 15: Experiment Registry

### File

- `backend/ml_factory/common/registry.py`

### Storage

SQLite database:

```text
runtime/storage/experiments.sqlite3
```

### Fields Stored

- Run ID.
- Timestamp.
- Dataset hash.
- Problem type.
- Algorithm.
- Hyperparameters.
- Metrics.
- Artifact path.
- Production flag.
- Tags.

### Features

- List historical runs.
- Mark a run as production.
- Download historical model artifacts.

## Step 16: Self-Describing PKL Artifacts

### File

- `backend/ml_factory/common/artifacts.py`

Each `model.pkl` stores:

- run ID
- problem type
- algorithm
- trained estimator
- preprocessor
- feature names
- target column
- training statistics
- metrics
- dataset hash
- hyperparameters
- training date
- feature importances
- SHAP explainer when available
- SHAP background when available
- cluster profiles
- label mapping
- quality report
- representative rows

### Why This Matters

The chatbot, prediction endpoint, report generator, and artifact download all use the same source of truth.

## Step 17: Performance Tuning

### Changes Made

- Chatbot artifact caching by run ID, path, mtime, and TTL.
- Deterministic chatbot fast paths.
- Compact LLM context and history.
- Smaller HPO budgets honored correctly.
- Optional model-family failures isolated.
- Wide feature matrices capped before correlation pruning.
- Class-imbalance threshold adjustment made consistent.

### Performance Results

| Dataset | Problem Type | Algorithm | Verdict | Primary Score | Total Seconds | Chat Predict Seconds |
| --- | --- | --- | --- | ---: | ---: | ---: |
| binary_churn | binary_classification | lightgbm | pass | 0.7273 | 4.5169 | 0.0585 |
| house_price | regression | lasso | pass | 0.9622 | 2.9698 | 0.0372 |
| customer_segments | clustering | kmeans | pass | 0.7331 | 0.5267 | n/a |
| review_sentiment | text_classification | tfidf_logistic | pass | 1.0000 | 0.0913 | 0.0376 |

### Chatbot Speed Improvement

Repeated chatbot test on a house-price artifact improved from:

```text
1.0553 seconds cold
0.0110 seconds cached
```

That is about a 96x speedup for the cached deterministic answer path.

## Step 18: Dataset Benchmark Harness

### File

- `backend/scripts/benchmark_datasets.py`

### Generated Datasets

- Binary churn classification.
- House price regression.
- Customer segmentation.
- Review sentiment NLP.

### Output Files

- `runtime/benchmarks/DATASET_BENCHMARK_REPORT.md`
- `runtime/benchmarks/benchmark_results.json`
- `runtime/benchmarks/datasets/*.csv`

### Why This Matters

It validates that the system works across different problem types, not only one demo CSV.

## Step 19: Startup Script

### File

- `scripts/start_ml_factory.ps1`

### Purpose

Starts all backend services and the frontend UI from one command:

```powershell
.\scripts\start_ml_factory.ps1
```

### Services Started

- Orchestrator on 8100.
- Data processing on 8101.
- Feature engineering on 8102.
- Supervised training on 8103.
- Unsupervised training on 8104.
- Evaluation on 8105.
- NLP on 8106.
- UI on 3100.

## Step 20: Tests

### Files

- `backend/tests/test_problem_classifier.py`
- `backend/tests/test_data_processing.py`
- `backend/tests/test_smote_safety.py`
- `backend/tests/test_feature_engineering.py`

### Coverage

- Problem classifier keyword overrides.
- Regression target selection.
- Identifier dropping.
- Duplicate removal.
- Missing value imputation.
- SMOTE skip for tiny minority class.
- SMOTE balancing when safe.
- Numeric range rescue.
- Encoding logic.
- Stable feature names.

### Last Known Verification

```text
python -m pytest
6 passed
```

Frontend build:

```text
npm run build
passed
```

Backend compile:

```text
python -m compileall backend
passed
```

## 4. Feature Checklist

| Feature | Status | Notes |
| --- | --- | --- |
| Multi-agent microservices | Built | Ports 8100-8106 |
| LangGraph orchestrator | Built | Conditional routing and rework |
| CSV upload | Built | UI and API |
| Multiple CSV joiner | Built | Conservative auto-join |
| Problem classifier | Built | Keyword-first with heuristic fallback |
| Data cleaning | Built | Missing, duplicates, identifiers, outliers |
| Data quality scorecard | Built | UI visible |
| Feature engineering | Built | Encoders, interactions, scaling |
| Supervised training | Built | Classification/regression |
| Unsupervised training | Built | KMeans, DBSCAN, Agglomerative |
| NLP training | Built | TF-IDF and LDA |
| Optuna HPO | Built | Supervised training |
| SMOTE | Built | Safety-guarded |
| Evaluation thresholds | Built | Adaptive |
| Rework loop | Built | Up to configured attempts |
| Experiment registry | Built | SQLite |
| Artifact download | Built | `model.pkl` |
| HTML report | Built | PDF not yet |
| SHAP support | Partially built | Depends on installed SHAP |
| Chatbot | Built | Decision-assistant style |
| LLM integration | Built for Anthropic | Requires env key |
| SSE progress | Built | Includes `node_progress` |
| Training trial bars | Built | HPO trial visual |
| Drift monitor | Built | Basic KS + PSI |
| Scheduled retraining | Not built | Future work |
| External market APIs | Not built | Future optional integration |
| Production deployment | Not done | Local dev only |

## 5. Current Known Limitations

1. Long-running jobs still execute in API/agent processes. Production should use a queue.
2. SSE events are in-memory. Restarting orchestrator loses live event history.
3. Artifact storage is local filesystem. Multi-host production needs object storage.
4. Target encoding should be made fold-aware.
5. PDF report export is not implemented yet.
6. SHAP may not be installed or may be expensive.
7. Drift monitoring should store full training distribution summaries.
8. Chatbot trend detection does not use external data yet.
9. Trial bars are estimated from orchestrator heartbeats, not true per-Optuna callbacks.
10. No authentication or authorization yet.

## 6. Recommended Next Improvements

### Priority 1: Durable Job System

Move pipeline execution from FastAPI background tasks to a durable worker queue:

- Redis Queue
- Celery
- Dramatiq
- Arq
- or cloud-native job workers

This prevents long HPO jobs from being tied to API process lifetime.

### Priority 2: Durable SSE/Event Store

Store pipeline events in Redis or Postgres so UI refresh can recover history.

### Priority 3: Schema-Aware Chat Input

Generate a form from artifact feature metadata so users can fill required fields without guessing names.

### Priority 4: Better Prediction Intervals

Replace MAE-based ranges with calibrated intervals:

- quantile regression
- conformal prediction
- bootstrapped intervals

### Priority 5: External Data Connectors

Optional connectors for domains like real estate, finance, or market benchmarks. These must be clearly labeled as external sources and timestamped.

### Priority 6: Full Integration Tests

Spin up all services, upload CSV, consume SSE to verdict, verify registry, load artifact, and chat with the result.

## 7. How to Run

From repo root:

```powershell
.\scripts\start_ml_factory.ps1
```

UI:

```text
http://localhost:3100
```

Backend health:

```text
http://localhost:8100/health
http://localhost:8101/health
http://localhost:8102/health
http://localhost:8103/health
http://localhost:8104/health
http://localhost:8105/health
http://localhost:8106/health
```

## 8. Local Network Note

When Vite prints:

```text
Network: http://192.168.0.3:3100/
```

that is not an online deployment. It means your local computer is listening on your local Wi-Fi/LAN IP because Vite was started with:

```powershell
--host 0.0.0.0
```

For local-only UI, use:

```powershell
npm run dev -- --host 127.0.0.1 --port 3100
```

## 9. Report Index

This single file consolidates the former engineering, performance-tuning, chatbot, and progress/timeout reports (those standalone files have since been removed), plus the benchmark output regenerated at `runtime/benchmarks/DATASET_BENCHMARK_REPORT.md`.

## 10. Final Assessment

The current system is a strong local prototype of a multi-agent ML factory. The strongest architectural decision is the self-describing artifact contract, because it allows training, evaluation, reports, prediction, and chat to use the same source of truth.

The weakest production link is execution durability. Long training jobs, local filesystem artifacts, and in-memory SSE are acceptable for local development but should be replaced before serious deployment.

The biggest product improvement so far is the chatbot evolution from a technical artifact reader into a client-facing decision assistant. It now explains model outputs in terms users care about: estimate, range, confidence, insight, and recommendation.
