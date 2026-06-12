# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Critical environment rules

- **Always use `backend\.venv`** (Python 3.11). A bare `python` on PATH resolves to an unrelated environment and has caused full-system outages. `scripts\start_ml_factory.ps1` enforces this and exits if the venv is missing.
- **Do not push this repo to GitHub.** Git is local-only by the owner's explicit instruction; no remote is configured.
- The installed stack is pandas 3.x / sklearn 1.9 (pinned in `backend/requirements.lock.txt`). pandas 3 infers `str` dtype for string columns, so `series.dtype == "object"` misses them — use `is_text_series()` from `ml_factory.common.utils`.
- Model pickles in `runtime/artifacts/` are tied to the sklearn version that trained them. If `joblib.load` fails with `ModuleNotFoundError` (e.g. `_loss`), retrain via a pipeline run instead of debugging the pickle.
- `ML_FACTORY_OPENROUTER_API_KEY` lives in the repo-root `.env` (never committed; template in `.env.example`). All settings use the `ML_FACTORY_` env prefix via `ml_factory/common/config.py`.

## Commands

```powershell
# Setup (once)
cd backend; py -3.11 -m venv .venv; .\.venv\Scripts\python -m pip install -r requirements.txt

# Tests (from backend/; pytest.ini sets testpaths=tests, pythonpath=.)
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pytest tests/test_llm_chain.py -k fallback   # single test

# Start/restart all 7 services + frontend (from repo root)
.\scripts\start_ml_factory.ps1 -Restart    # logs land in runtime/logs/<service>.{out,err}.log

# Live smoke test of the OpenRouter chain (+ optional chatbot paths against a run id)
cd backend; .\.venv\Scripts\python.exe -m scripts.llm_smoke [run_id]

# Frontend dev server (started by start_ml_factory.ps1; manual alternative)
cd frontend; npm run dev -- --host 0.0.0.0 --port 3100
```

There is no linter configured. Async tests use plain `asyncio.run()` inside sync test functions (no pytest-asyncio).

## Architecture

Seven FastAPI microservices communicate over HTTP: the orchestrator (port 8100) plus six agent services (data_processing 8101, feature_engineering 8102, supervised_training 8103, unsupervised_training 8104, evaluation 8105, nlp 8106). Service entrypoints in `backend/services/*/main.py` are thin wrappers; all logic lives in the `backend/ml_factory/` package. React/Vite UI on 3100 (`frontend/src/main.jsx` plus `frontend/src/components/`).

**Pipeline flow** (`ml_factory/orchestration/runtime.py`): a LangGraph state machine — classify → data_processing → (feature_engineering → train_supervised|train_unsupervised, or train_nlp for text) → evaluate → finalize. The evaluation agent acts as peer reviewer: a `fail` verdict routes back to the trainer with structured feedback, up to `max_rework_attempts`. The orchestrator calls agent services through `AsyncRetryClient` (`ml_factory/common/http.py`), which retries with backoff and emits IAC telemetry spans. Progress streams to the UI via SSE on `/runs/{id}/events`. `POST /runs` rejects duplicate submissions of in-progress work with 409 (`ActiveRunRegistry` in runtime.py fingerprints problem statement + target + file bytes; the slot frees when the run finishes).

**LLM layer** (`ml_factory/llm/`): provider-agnostic streaming over OpenRouter's OpenAI-compatible API. `FallbackChain` tries free models in order (chain configured in `config.py` `openrouter_models`) with per-model retries and circuit breakers. Key invariant: a model that fails *before* yielding text is replaced silently; failure *after* yielding raises `LLMStreamInterruptedError` so callers finish deterministically instead of duplicating output. `get_chat_llm()` returns `None` when no key is configured — every caller must degrade gracefully.

**Chatbot** (`ml_factory/agents/chatbot.py`): artifact-grounded decision assistant hosted by the orchestrator. Routing: parsed `key: value` pairs go to the prediction path *only if* at least one key canonicalizes to a trained feature (`_known_features_only`); otherwise deterministic Q&A handlers, then LLM general Q&A. The LLM only rewrites grounded payloads — the trained artifact is the source of truth, and the deterministic formatter is the terminal fallback so `/chat` always answers. Blocking inference (sklearn/SHAP) must go through `asyncio.to_thread`.

**Observability** (`ml_factory/observability/`): agents move through `IDLE/PLANNING/EXECUTING_TOOL/AWAITING_PEER_REVIEW/RETRYING/SUCCESS/FAILED`. `TelemetryHub.emit()` persists to SQLite (`runtime/storage/telemetry.sqlite3`) and fans out to SSE subscribers (`/telemetry/stream`, `/telemetry/agents`, `/telemetry/runs/{id}`). Telemetry is fail-open by design — it must never break the pipeline. Node→agent mapping lives in `NODE_AGENT` in runtime.py.

**Evaluation** (`ml_factory/evaluation/`): every pipeline run is auto-scored after completion (wired in the orchestrator's `/runs` background task). Heuristic dimensions (task completion, execution accuracy, latency, cost efficiency) are computed from telemetry; semantic alignment uses LLM-as-Judge at temperature 0 with **separate rubrics** for pipeline runs vs chat turns (`judge.py`). Missing dimensions renormalize the composite weight rather than scoring zero. Records persist to `runtime/storage/evaluations.sqlite3`; chat turns are judged on demand via `POST /evaluations/chat`.

**Artifacts** (`ml_factory/common/artifacts.py`): `ModelArtifact` is a self-describing dataclass (model + preprocessor + training statistics + metrics + feature importances + representative rows) pickled to `runtime/artifacts/<run_id>/model.pkl` and registered in SQLite (`ml_factory/common/registry.py`). The chatbot, drift monitor, and report generator all work exclusively from this artifact.

`runtime/` is generated machine-local state (artifacts, logs, reports, SQLite, benchmarks) — gitignored, safe to clear, never put source there.
