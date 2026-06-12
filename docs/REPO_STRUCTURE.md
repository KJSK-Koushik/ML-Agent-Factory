# ML Factory Repository Structure

This repository is organized around a simple rule: source code, documentation, sample inputs, and generated runtime state live in separate top-level folders.

## Top-Level Folders

| Path | Purpose |
| --- | --- |
| `backend/` | Python backend source, FastAPI services, agents, shared contracts, tests, and backend scripts. |
| `frontend/` | React/Vite/Tailwind application source and package metadata. |
| `scripts/` | Repo-level scripts used to run the full local system. |
| `docs/` | Human-authored documentation and engineering reports. |
| `data/samples/` | Small sample CSVs used for smoke testing or demos. |
| `runtime/` | Generated local state: trained artifacts, HTML reports, logs, benchmarks, and SQLite registry. |

## Backend Layout

```text
backend/
├── ml_factory/
│   ├── agents/             # ML/data/chat agent implementations
│   ├── common/             # Pydantic schemas, config, artifacts, registry, logging, HTTP retry
│   ├── llm/                # OpenRouter client, model fallback chain, circuit breaker
│   ├── observability/      # Agent state machine, telemetry store, live event fanout
│   ├── evaluation/         # Quality scoring: heuristics + LLM-as-Judge + eval store
│   └── orchestration/      # Pipeline state machine and SSE progress runtime
├── services/               # FastAPI app entrypoints per microservice
├── scripts/                # Backend utilities such as dataset benchmarks
├── tests/                  # Unit tests
├── requirements.txt
└── pytest.ini
```

## Runtime Layout

```text
runtime/
├── artifacts/              # Per-run model.pkl, parquet, preprocessor, metadata
├── benchmarks/             # Generated benchmark datasets, outputs, benchmark reports
├── logs/                   # Service stdout/stderr logs from start_ml_factory.ps1
├── reports/                # Generated per-run HTML reports
└── storage/                # SQLite experiment registry
```

`runtime/` is ignored by Git because it is machine-local output. The application creates these folders automatically.

## Why This Structure

- Source code is easy to scan because generated files are no longer mixed into `backend/`.
- Reports are discoverable under `docs/reports/` instead of being split across the root, backend, and benchmark folders.
- Local runtime data can be cleared, backed up, or excluded from source control as one unit.
- Backend configuration now resolves runtime paths from the project root, so services behave consistently no matter which working directory starts Python.
