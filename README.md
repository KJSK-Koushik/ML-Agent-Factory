# ML Factory

Autonomous multi-agent ML pipeline:

- Drop CSV files and describe the problem in plain English.
- Agents clean data, engineer features, train models, evaluate quality, loop on structured feedback, save self-describing artifacts, and expose a grounded chatbot.
- Services communicate over HTTP and stream pipeline progress with Server-Sent Events.
- The chatbot's language layer runs on OpenRouter with a free-model fallback chain, retries with exponential backoff, and per-model circuit breakers (`backend/ml_factory/llm/`). Configure `ML_FACTORY_OPENROUTER_API_KEY` in `.env` (see `.env.example`).
- Live observability (`backend/ml_factory/observability/`): every agent reports its state (`IDLE`, `PLANNING`, `EXECUTING_TOOL`, `AWAITING_PEER_REVIEW`, `RETRYING`, `SUCCESS`, `FAILED`), inter-agent calls are traced with correlation ids, and the UI renders a live dashboard from `GET /telemetry/stream`.
- Automated quality scoring (`backend/ml_factory/evaluation/`): every run is scored 0-1 on task completion, execution accuracy, semantic alignment (LLM-as-Judge over OpenRouter), latency, and cost efficiency; chat answers can be judged via `POST /evaluations/chat`.

## Repository layout

```text
ML-Agent-Factory/
├── backend/                 # FastAPI services, agents, shared ML code, tests
│   ├── ml_factory/           # Core Python package
│   │   ├── agents/           # Data, feature, training, evaluation, NLP, chat logic
│   │   ├── common/           # Schemas, settings, artifacts, registry, HTTP utilities
│   │   ├── llm/              # OpenRouter client, fallback chain, circuit breakers
│   │   ├── observability/    # Agent states, telemetry store, SSE fanout
│   │   ├── evaluation/       # Quality scoring: heuristics + LLM-as-Judge
│   │   └── orchestration/    # LangGraph runtime and SSE event flow
│   ├── services/             # Independently restartable FastAPI entrypoints
│   ├── scripts/              # Backend maintenance and benchmark scripts
│   └── tests/                # Unit tests
├── frontend/                 # React + Vite + Tailwind UI
├── scripts/                  # Repo-level developer scripts
├── docs/                     # End-to-end guide + historical build report
├── data/samples/             # Small local sample CSVs
└── runtime/                  # Generated artifacts, logs, reports, SQLite, benchmarks
```

`runtime/` is intentionally generated local state. It contains trained `model.pkl` files, HTML reports, logs, benchmark output, and the experiment registry. Keep source code and docs outside `runtime/`.

## Services

| Service | Port |
| --- | ---: |
| Orchestrator | 8100 |
| Data Processing Agent | 8101 |
| Feature Engineering Agent | 8102 |
| Supervised Training Agent | 8103 |
| Unsupervised Training Agent | 8104 |
| Evaluation Agent | 8105 |
| NLP Agent | 8106 |
| React UI | 3100 |

## Local backend

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt   # or requirements.lock.txt for the pinned, verified set
python -m pytest
```

`scripts\start_ml_factory.ps1` requires `backend\.venv` and refuses to fall back to whatever `python` is on PATH.

Run agents in separate terminals:

```powershell
uvicorn services.orchestrator.main:app --host 0.0.0.0 --port 8100
uvicorn services.data_processing.main:app --host 0.0.0.0 --port 8101
uvicorn services.feature_engineering.main:app --host 0.0.0.0 --port 8102
uvicorn services.supervised_training.main:app --host 0.0.0.0 --port 8103
uvicorn services.unsupervised_training.main:app --host 0.0.0.0 --port 8104
uvicorn services.evaluation.main:app --host 0.0.0.0 --port 8105
uvicorn services.nlp.main:app --host 0.0.0.0 --port 8106
```

Or start everything at once from the repo root:

```powershell
.\scripts\start_ml_factory.ps1
```

If services are already running and you want to reload them after configuration changes:

```powershell
.\scripts\start_ml_factory.ps1 -Restart
```

## Local frontend

```powershell
cd frontend
npm install
npm run dev -- --host 0.0.0.0 --port 3100
```

## Documentation

- `docs/ML_FACTORY_GUIDE.md` — the end-to-end guide: core concepts, full system architecture (Mermaid diagrams), folder-by-folder concept map, and a suggested code-reading path. Start here.
- `docs/reports/ML_FACTORY_COMPLETE_PROJECT_REPORT.md` — historical build log (snapshot from 2026-05-12; predates the OpenRouter LLM layer, observability, and the evaluation framework).
- `CLAUDE.md` — environment rules, commands, and architecture invariants for working on the codebase.
