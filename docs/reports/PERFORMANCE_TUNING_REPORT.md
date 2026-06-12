# ML Factory Performance Tuning Report

## What Changed

1. Chatbot artifact caching
   - `ArtifactChatbot` now caches loaded `model.pkl` artifacts by run ID, artifact path, mtime, and TTL.
   - Repeated `/chat`, `/predict`, `/explain`, `/data-stats`, and cluster profile calls no longer deserialize the same pkl on every request.

2. Deterministic chatbot fast paths
   - The chatbot now answers common artifact-grounded questions without LLM latency:
     - `key=value` live predictions
     - JSON live predictions
     - what-if changes based on the last structured prediction
     - metrics from the saved evaluation report
     - top feature importances
     - cluster profile lookup
     - column statistics lookup
   - LLM calls are now reserved for genuinely conversational questions.

3. Compact LLM context and history
   - Artifact prompt context is capped to the most useful metrics, top feature importances, representative rows, and feature statistics.
   - Long chat histories are compacted before LLM streaming.

4. More efficient supervised training smoke runs
   - Low trial budgets now stay low: `hpo_trials=6` runs one trial per model family instead of forcing three per family.
   - Optional model-family failures are isolated so one estimator does not kill the whole supervised agent.

5. Safer wide-feature pruning
   - Feature engineering caps correlation pruning work for very wide matrices to avoid quadratic correlation cost.

6. More consistent adaptive thresholds
   - Evaluation now applies the class-imbalance difficulty adjustment for minority/majority ratios below `0.40`, matching the SMOTE activation threshold and data quality warning.

## Dataset Benchmark Results

Full reproducible output: `runtime/benchmarks/DATASET_BENCHMARK_REPORT.md`

| Dataset | Problem Type | Algorithm | Verdict | Primary Score | Threshold | Total Seconds | Chat Predict Seconds |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| binary_churn | binary_classification | lightgbm | pass | 0.7273 | 0.7100 | 4.5169 | 0.0585 |
| house_price | regression | lasso | pass | 0.9622 | 0.6500 | 2.9698 | 0.0372 |
| customer_segments | clustering | kmeans | pass | 0.7331 | 0.2500 | 0.5267 | n/a |
| review_sentiment | text_classification | tfidf_logistic | pass | 1.0000 | 0.7500 | 0.0913 | 0.0376 |

## Interpretation

- The chatbot path is now fast enough for interactive use on local artifacts. Cached prediction probes are below 100 ms across supervised and NLP artifacts.
- Direct repeated chatbot test on the house-price artifact improved from `1.0553s` on cold load to `0.0110s` once cached, a `95.94x` speedup for the deterministic answer path.
- Supervised training remains the dominant cost, as expected. Even with a six-trial smoke budget, tree and boosting models dominate runtime.
- Clustering and NLP are fast on small to medium datasets and are not the current bottleneck.
- Adaptive evaluation behaves better for imbalanced churn data: the model still reports the real F1 score, but the pass/fail threshold reflects dataset difficulty.

## Remaining Bottlenecks

1. SHAP is optional and can be expensive when installed. For production, compute SHAP asynchronously or only for the selected model and sampled rows.
2. Training still runs inside API worker processes in the local deployment. Production should move HPO to queued workers.
3. Artifact caching is per orchestrator process. Multi-process deployments should use local process caches plus shared artifact storage.
4. The benchmark uses synthetic datasets. The next validation pass should include messy real-world CSVs with date columns, high-cardinality business IDs, and mixed locale number formats.

## Commands

```powershell
cd D:\ML-Agent-Factory\backend
python scripts\benchmark_datasets.py
python -m pytest
```
