# ML Factory Engineering Reports

## Architecture Review

Top risks:

1. Over-fragmented services increase orchestration failure modes. The design gets clean agent boundaries, but every handoff becomes a possible timeout, schema mismatch, or artifact path bug. The mitigation in this implementation is a shared typed core package for schemas, artifact IO, logging, registry, and HTTP retries.
2. Rework loops can waste compute unless failures are structured. The implementation treats evaluation feedback as machine-actionable diagnosis fields rather than prose.
3. Chatbot hallucination cannot be solved by prompting alone. The implementation grounds model facts in artifact context and deterministic tools.
4. Preprocessing portability is the difference between a demo and a production system. Every pkl stores the model, preprocessor, feature names, training statistics, metrics, dataset hash, training date, explainability payloads, and representative rows.
5. Scale breaks first at long-running training and local storage. This build uses local files and SQLite for a shippable developer version, but the first production migration should move artifacts to object storage and execution to queued workers.

Additional ideas added:

1. Schema contract memory for future upload validation.
2. Leakage sentinel to catch post-outcome or suspiciously predictive columns.
3. Cost-aware model selection to avoid choosing a complex model for marginal metric lift.

---

### Step Report: Shared Backend Contracts and Persistence

**What was built**
Implemented the foundational backend package under `backend/ml_factory/common`: `schemas.py` for Pydantic request/response models, `config.py` for environment-backed settings, `logging.py` for structured JSON transition logs, `http.py` for async `httpx` calls with 3 exponential-backoff retries, `artifacts.py` for self-describing `ModelArtifact` persistence, `registry.py` for the SQLite experiment registry, `utils.py` for hashing and JSON conversion, and `problem_classifier.py` for keyword-first problem classification.

**Why this approach**
The system is intentionally split into independently restartable services, but allowing every service to invent its own payloads would be the fastest path to integration rot. A shared library is the right compromise: agents remain separate HTTP processes while using one canonical contract for pipeline state, model artifacts, metrics, and evaluation feedback. SQLite is used because the registry needs transactional local durability without adding infrastructure. The artifact is a dataclass rather than a loose dict so pickle payloads remain explicit and discoverable.

**How it works**
Every agent imports Pydantic schemas from `common.schemas`. Inter-service calls go through `AsyncRetryClient`, which uses `httpx.AsyncClient`, retries failures three times, and backs off exponentially. `ArtifactStore` creates a run-scoped directory and saves intermediate parquet files plus a final `model.pkl`. `ModelArtifact.context()` returns a JSON-safe snapshot used by report generation and chatbot grounding. `ExperimentRegistry` writes run metadata into SQLite using short-lived connections so services do not share mutable connection state.

**What we gained**
This step gives the whole system a stable spine: a model trained by port 8103 can be evaluated by port 8105, listed by port 8100, downloaded later, and loaded by the chatbot without special cases. It also means every pkl is self-describing rather than just a raw estimator, which prevents the common AutoML failure where inference cannot reproduce training-time transformations.

**What would break without this**
Without shared schemas and artifact IO, each agent would quietly diverge: one service might call the target `label`, another `target_column`; one might save transformed features without the scaler; the chatbot might cite metrics that were never persisted. The first restart or historical download would expose the inconsistency.

**Open risks / what to improve next**
Parquet support depends on `pyarrow` or `fastparquet`; production packaging should pin one explicitly if needed. SQLite is sufficient for local development but should be moved behind a repository interface before introducing concurrent distributed trainers. Artifact pickles are trusted local files; production should add artifact signing and versioned migration.

---

### Step Report: Data Processing, Feature Engineering, Quality, Join, Drift, and Reporting

**What was built**
Implemented `DataProcessingAgent` in `backend/ml_factory/agents/data_processing.py`, `DataQualityAnalyzer` in `data_quality.py`, `MLPreprocessor` and `FeatureEngineeringAgent` in `feature_engineering.py`, `AutoDataJoiner` in `data_joiner.py`, `DriftMonitor` in `drift.py`, and `AutoReportGenerator` in `reporting.py`. The data agent now removes duplicates, drops identifier and >80% missing columns, imputes numeric gaps with median or KNN depending on severity, fills categorical gaps, clips IQR outliers, handles infinite values, detects targets, and emits column profiles plus a data health scorecard. The feature agent rescues numeric-looking strings, one-hot encodes low-cardinality categoricals, ordinal encodes medium-cardinality categoricals, target-encodes high-cardinality categoricals with smoothing, creates interaction features, drops near-zero and highly correlated features, and scales the final matrix.

**Why this approach**
The preprocessing pipeline is implemented as a reusable sklearn-compatible transformer rather than a one-off dataframe script. That is a strong design constraint because live inference and chatbot predictions must apply exactly the same transformations as training. Encoding choices are intentionally tiered by cardinality: one-hot is readable and robust for small sets, ordinal encoding avoids exploding medium-cardinality feature spaces, and smoothed target encoding handles high-cardinality columns without memorizing rare categories. KNN imputation is reserved for larger numeric gaps where median fill would flatten useful structure. IQR clipping is conservative and deterministic, which is appropriate for business CSVs where extreme values are often entry errors but sometimes real.

**How it works**
The data processing agent loads the uploaded CSV, classifies the problem to find a target, computes a pre-training scorecard, replaces infinities, drops duplicate rows, removes likely pure identifiers, and applies missing-value/outlier handling while preserving the target. It saves `processed.parquet` under the run directory. The feature engineering agent loads that parquet file, splits target and features, fits `MLPreprocessor`, saves `features.parquet`, `target.parquet`, `preprocessor.pkl`, and `feature_metadata.json`. The preprocessor first converts range strings like `1000-1500` into midpoints when at least 80% of a column is numeric-like, then builds encoded features, interaction terms from high-variance columns, removes unstable/redundant features, and fits `StandardScaler`. Drift monitoring compares new inference data against training data with KS statistics and PSI. Reporting renders an HTML report from the persisted artifact.

**What we gained**
The pipeline can now handle messy analyst spreadsheets rather than only clean benchmark data. It can rescue columns that would otherwise be treated as useless text, preserve signal from high-cardinality business keys without one-hot explosion, and flag class imbalance or high-missing columns before training begins. This means a sales dataset with 50% categorical columns, range-formatted income buckets, and 20-40% missing numeric fields can still produce a valid training matrix instead of collapsing into dropped columns or leakage-prone encodings.

**What would break without this**
Without durable preprocessing, any trained model would be unusable for future prediction because the system would not know how to transform fresh inputs. Without the quality scorecard, training failures would look like model failures even when the real cause is missingness, imbalance, or redundant features. Without smoothed target encoding, high-cardinality categoricals would either blow up feature count or leak target values for rare categories.

**Open risks / what to improve next**
The target encoder currently fits on the full training fold at feature-engineering time; a stricter implementation should use out-of-fold target encoding inside cross-validation to further reduce leakage. The report generator is HTML-first; PDF export should be added through a renderer such as Playwright or WeasyPrint. The data joiner makes conservative proposals by shared names and overlap, but production should add cardinality checks, key uniqueness diagnostics, and a UI approval workflow before executing joins.

---

### Step Report: Supervised, Unsupervised, and NLP Training Agents

**What was built**
Implemented `SupervisedTrainingAgent` in `backend/ml_factory/agents/supervised_training.py`, `UnsupervisedTrainingAgent` in `unsupervised_training.py`, and `NLPAgent` in `nlp.py`. The supervised trainer supports classification and regression with Optuna HPO, model pools including RandomForest, GradientBoosting, Logistic/Ridge/Lasso, and optional XGBoost/LightGBM when installed. It applies SMOTE safely for imbalanced classes, detects overfit and underfit, computes feature importances, builds SHAP explainers when possible, and creates a confidence projection for heatmap visualization. The unsupervised trainer searches KMeans, DBSCAN, and Agglomerative clustering with PCA when feature count exceeds 30, then generates cluster personas. The NLP agent handles TF-IDF text classification and LDA topic modeling.

**Why this approach**
The trainer is deliberately model-family diverse rather than a thin wrapper around one AutoML library. Linear models establish a simple baseline, tree ensembles handle nonlinear mixed-feature data, and XGBoost/LightGBM are used opportunistically because they are strong tabular learners but can be optional in constrained environments. Optuna is used because Bayesian search finds decent hyperparameters with fewer trials than grid search. SMOTE is guarded by minority-class sample checks because applying it blindly can crash or fabricate unstable synthetic data. The unsupervised agent compares fundamentally different cluster assumptions instead of tuning only KMeans, which matters because density-shaped clusters and centroid-shaped clusters fail in different ways.

**How it works**
The supervised trainer loads transformed feature parquet, target parquet, and feature metadata. It label-encodes classification targets, creates a stratified validation split when safe, applies SMOTE if the minority/majority ratio is below 0.40 and the minority class has enough samples, then gives each model family a share of the configured Optuna trial budget. Each candidate is scored on validation F1 or R², tagged with train/validation gap diagnostics, and the best non-overfit model is selected. SHAP uses `TreeExplainer` for tree models and `LinearExplainer` for linear models when the dependency supports the estimator. The unsupervised trainer optionally PCA-reduces wide matrices, evaluates cluster labels with silhouette score, stores labels for Agglomerative because it has no `predict`, and computes per-cluster differentiators from the transformed feature space. NLP training either fits TF-IDF classifiers against a label or fits LDA topics from a text column.

**What we gained**
This step turns cleaned features into auditable model artifacts. The pipeline can now produce supervised models with imbalance handling, avoid selecting models that only memorize training data, surface feature drivers, and support cluster outputs with human-readable personas. It also means text-heavy datasets no longer fall through the tabular path; review/sentiment/topic tasks get a fit-for-purpose NLP branch.

**What would break without this**
Without guarded SMOTE, small minority classes would either crash training or generate synthetic samples from too little evidence. Without overfit detection, the registry could bless a high train-score model that fails on new data. Without storing SHAP and feature importances in the artifact, the chatbot and report would have no deterministic source for explanations. Without cluster profiles, unsupervised output would be just labels, which is not useful to a business analyst.

**Open risks / what to improve next**
The HPO budget is split across model families for simplicity; production should add early stopping and pruning per trial. SHAP explainers can be large and estimator-specific, so artifact size should be monitored. The confidence heatmap currently uses t-SNE rather than UMAP to avoid adding another dependency; UMAP would be better for large datasets. Cluster personas are based on transformed features, which is mechanically reliable but less business-friendly than profiles mapped back to original feature names.

---

### Step Report: Evaluation, Orchestration, SSE, Chatbot, and Service Entrypoints

**What was built**
Implemented `EvaluationAgent` in `backend/ml_factory/agents/evaluation.py`, `ArtifactChatbot` in `chatbot.py`, the LangGraph orchestration runtime in `backend/ml_factory/orchestration/runtime.py`, and FastAPI service entrypoints under `backend/services/*/main.py` for all required ports. The orchestrator exposes upload-driven run creation, SSE progress streaming, registry listing, production tagging, artifact download, report serving, prediction, chat, explanation, cluster profile, data stats, and drift endpoints.

**Why this approach**
Evaluation is separated from training so quality thresholds and failure diagnosis are not biased by the trainer that produced the model. The orchestrator uses LangGraph because the pipeline is naturally a state machine with conditional routing, rework, and finalization. HTTP calls remain async and retried through the shared client, preserving the independently restartable service contract. The chatbot is implemented as artifact-grounded tooling first and LLM narration second because deterministic inference, metrics, and statistics must be correct even when no Anthropic key is configured.

**How it works**
The orchestrator accepts one or more CSV uploads, optionally joins multiple files, starts a background pipeline, and streams `node_started`, `node_completed`, `rework_triggered`, and `verdict` events over SSE. The LangGraph flow runs `classify -> data_processing -> feature_engineering or nlp -> supervised/unsupervised/nlp training -> evaluate -> finalize`, looping back to supervised training when evaluation returns `fail` and attempts remain. Evaluation computes an adaptive threshold from problem type and data quality, then returns structured feedback such as `overfit`, `underfit`, `class_imbalance`, `low_cluster_separation`, or `insufficient_signal`. Finalization stores the run in SQLite and generates an HTML report. Chat loads the saved `ModelArtifact`, answers metric and importance questions from artifact context, runs live inference through the stored preprocessor/model, returns SHAP values when available, warns on out-of-distribution inputs, and streams responses.

**What we gained**
This step turns isolated agents into a usable autonomous system. A user can upload data once, watch the graph progress in real time, get automatic rework when a model misses its adaptive threshold, download a pkl, open an HTML report, and query the trained artifact conversationally. The system now has a deterministic path for the highest-priority pkl-to-chatbot mode rather than treating chat as a generic assistant bolted onto the side.

**What would break without this**
Without the orchestration state machine, services would be callable but not a product; there would be no rework loop, no event stream, no final registry record, and no consistent routing between supervised, unsupervised, and NLP paths. Without the artifact-grounded chatbot, the UI could easily hallucinate metrics or explanations that were not produced by training. Without adaptive evaluation, small/noisy datasets would be judged by the same bar as large clean datasets, causing unnecessary terminal failures.

**Open risks / what to improve next**
The event bus is in-process, so SSE history is lost if the orchestrator restarts; production should move events to Redis or a durable queue. Background tasks run inside the API process, which is acceptable for local development but should become worker jobs for long HPO runs. Drift currently compares incoming data to representative rows from the artifact; full production drift should store a compact training reference distribution for every numeric feature.

---

### Step Report: React UI

**What was built**
Implemented the frontend application under `frontend/`: `package.json`, Vite/Tailwind configuration, `src/main.jsx`, and `src/styles.css`. The UI includes multi-CSV upload, plain-English problem input, optional target selection, live SSE pipeline graph, data quality scorecard, model report card, feature-importance chart with Recharts, cluster profile cards, split-panel pkl-to-chatbot mode, artifact/report links, and an experiment registry table.

**Why this approach**
The UI is an operational tool, not a marketing site, so it prioritizes dense status, fast scanning, and direct controls. A graph-like node strip shows pipeline state without forcing users to read logs. The chatbot is placed beside the model report card because users need grounding context while asking questions. Recharts is used for feature importance because it gives responsive charting with very little custom rendering. Tailwind keeps styling local and consistent without introducing a heavy component framework.

**How it works**
The upload form posts `multipart/form-data` to `POST /runs`, receives a `run_id`, and immediately opens an `EventSource` to `/runs/{run_id}/events`. Incoming SSE events are stored in React state, and the latest event per node drives the graph status. The data-processing event feeds the scorecard, training events feed feature importance and cluster cards, the final verdict event feeds the report card and artifact links, and the registry is refreshed when a run finishes. Chat sends history and the new user message to `/chat`, reads the streaming response body, and incrementally updates the assistant bubble.

**What we gained**
The system is now usable end-to-end by a non-ML user: upload data, watch progress, inspect health warnings, see the final model, open reports, download pkl artifacts, and ask grounded questions. The live graph also makes the autonomous rework loop visible, which is important because otherwise a retrying agent system feels stalled rather than intelligent.

**What would break without this**
Without the UI, the backend would satisfy APIs but not the core promise of no-code model creation. Without SSE rendering, long-running HPO would look like a frozen request. Without the split chatbot panel, users could ask model questions without seeing which artifact and metrics ground the answer.

**Open risks / what to improve next**
The UI currently keeps event history only in browser state; refreshing during a run loses the visual history because the backend event bus is in-memory. Production should add resumable event replay. The registry table is a concise comparison view but should add explicit side-by-side run selection. The chat parser accepts free text but live inference is more reliable when the UI also provides a schema-driven form generated from artifact feature metadata.

---

### Step Report: Unit Test Coverage

**What was built**
Added unit tests under `backend/tests`: `test_problem_classifier.py`, `test_data_processing.py`, `test_smote_safety.py`, and `test_feature_engineering.py`. These cover keyword-first problem classification, target selection, identifier dropping, duplicate handling, imputation, SMOTE safety for tiny minority classes, SMOTE balancing when safe, numeric range rescue, cardinality-aware encoding, and stable transformed feature names.

**Why this approach**
The requested tests focus on the parts of the pipeline most likely to create silent downstream failures. Problem classification controls the entire state-machine route. Data processing mutates the raw dataset and can accidentally drop signal or keep IDs. SMOTE is useful but brittle on small class counts. Feature encoding must be deterministic because the same transformer is reused for live inference.

**How it works**
The tests construct small in-memory dataframes and temporary CSVs, then exercise the production classes directly. The data-processing test uses a temporary `ArtifactStore` so it verifies the real persisted parquet path. The SMOTE tests call the safety helper directly to prove it skips invalid cases and balances valid imbalanced cases. The feature engineering test lowers cardinality thresholds to force all encoding branches on a tiny dataset.

**What we gained**
The system now has regression checks for the highest-blast-radius preprocessing and routing decisions. If someone later relaxes identifier detection, changes classifier keyword precedence, or applies SMOTE without enough minority samples, tests will fail before the bug reaches an end-to-end run.

**What would break without this**
A small change in classifier regex could route churn prediction into clustering. A SMOTE parameter change could make rare-event datasets crash. A feature engineering change could produce mismatched training and inference feature order. These are exactly the kinds of failures that are expensive to diagnose after a long HPO run.

**Open risks / what to improve next**
The tests are focused unit tests, not full integration tests across running HTTP services. The next layer should spin up agent apps with `httpx.AsyncClient` or containers and verify a complete SSE-backed pipeline on a tiny dataset. Model-quality tests should use loose thresholds because deterministic correctness matters more than benchmark scores in CI.

---

## Final Master Report

**Step summaries**

1. Shared Backend Contracts and Persistence: Created the common schema, settings, logging, retry HTTP, artifact, registry, hashing, and problem-classification spine used by every service.
2. Data Processing, Feature Engineering, Quality, Join, Drift, and Reporting: Built robust CSV cleaning, data health scoring, reusable sklearn preprocessing, automatic multi-CSV join detection/execution, drift monitoring, and HTML report generation.
3. Supervised, Unsupervised, and NLP Training Agents: Built Optuna-backed supervised training, guarded SMOTE, SHAP/importance capture, clustering search with personas, topic modeling, and text classification.
4. Evaluation, Orchestration, SSE, Chatbot, and Service Entrypoints: Built adaptive threshold evaluation, LangGraph orchestration with rework, FastAPI services for all ports, registry/artifact endpoints, SSE progress, and artifact-grounded chat tools.
5. React UI: Built the no-code upload flow, live pipeline graph, quality scorecard, results dashboard, registry table, artifact links, and split-panel chatbot.
6. Unit Test Coverage: Added focused regression tests for problem routing, data processing, SMOTE safety, and feature encoding.

**Overall architecture assessment**

The strongest part of the architecture is the artifact contract. Every trained pkl is self-describing: estimator, preprocessor, feature names, training statistics, metrics, dataset hash, hyperparameters, representative rows, quality report, importances, and optional SHAP/cluster context live together. That makes evaluation, reports, downloads, live inference, and chat all refer to one source of truth.

The service split is clean and matches the requested autonomous-agent model, but it is also the largest operational burden. The implementation reduces drift with shared contracts and async retried HTTP calls, yet production would still need service discovery, centralized tracing, durable events, and worker orchestration. Local filesystem paths are fine for a developer workstation, but a multi-host deployment would need object storage or mounted shared storage immediately.

The weakest link is long-running execution inside FastAPI background tasks plus in-memory SSE state. It is good enough for local runs and demos, but the first production failure would likely be an orchestrator restart or a long HPO run outliving the API process. The second likely failure point is target encoding leakage on small datasets because the current encoder is fit before validation splitting. The third is drift monitoring because it currently uses representative rows rather than persisted distribution sketches from the whole training set.

**Where this would break first in production**

It would break first under concurrent large jobs: uploads, parquet writes, HPO, SHAP computation, and SSE all share the same local process/disk assumptions. A few large CSVs or several 40-trial HPO runs would saturate CPU and memory. The right production move is to keep FastAPI as the control plane and move agent execution to queued workers with artifact storage in S3/GCS/Azure Blob and events in Redis/Kafka/Postgres.

**Top 3 improvements next**

1. Replace FastAPI background execution and in-memory events with a durable job queue plus resumable event log. This makes rework loops reliable across restarts and lets workers scale independently.
2. Move feature engineering into fold-aware training pipelines, especially target encoding, so validation metrics are stricter and leakage-resistant.
3. Add full integration tests that launch all service apps, upload a tiny CSV, consume SSE to terminal verdict, verify registry rows, load the pkl, and run chatbot prediction against the artifact.
