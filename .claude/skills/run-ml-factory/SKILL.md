---
name: run-ml-factory
description: Start, restart, health-check, and verify the ML Agent Factory locally — all 7 backend services plus the React UI — including running an end-to-end pipeline and chat smoke test. Use when asked to run, launch, restart, or verify the app.
---

# Run ML Agent Factory

## Start or restart everything

```powershell
# From the repo root. -Restart kills stale listeners on the ports first.
.\scripts\start_ml_factory.ps1 -Restart
```

The script requires `backend\.venv` and exits with instructions if it is missing. Healthy output lists all seven services as `ok` (orchestrator 8100, data_processing 8101, feature_engineering 8102, supervised_training 8103, unsupervised_training 8104, evaluation 8105, nlp 8106) and the UI at `http://localhost:3100`.

If a service is not `ok`, read `runtime\logs\<service>.err.log` — the most common cause historically is the wrong Python environment (must be `backend\.venv`).

## Verify with a real end-to-end run

PowerShell 5.1 has no `Invoke-RestMethod -Form`; use `curl.exe` for multipart upload:

```powershell
$r = curl.exe -s -X POST http://localhost:8100/runs `
  -F "problem_statement=Predict which customers will churn" `
  -F "files=@D:\ML-Agent-Factory\data\samples\tmp_progress_churn.csv" | ConvertFrom-Json
$runId = $r.run_id
# Poll until the run finishes (404 until the result exists; ~30-60s for the sample CSV)
Invoke-RestMethod "http://localhost:8100/runs/$runId"
```

A good run returns `verdict: pass`. Then check the subsystems:

```powershell
Invoke-RestMethod "http://localhost:8100/telemetry/runs/$runId"   # agent states + IAC spans
Invoke-RestMethod "http://localhost:8100/evaluations/$runId"      # auto-scored quality record
```

## Chat smoke test

`/chat` streams SSE. Pass the JSON body via a temp file — inline `-d` quoting gets mangled on Windows:

```powershell
Set-Content -Path $env:TEMP\chatbody.json -Encoding ascii -Value ('{"run_id":"' + $runId + '","message":"Is this model trustworthy?","history":[]}')
curl.exe -s -N -X POST http://localhost:8100/chat -H "Content-Type: application/json" -d "@$env:TEMP\chatbody.json" --max-time 120
```

Expect `data: {"chunk": ...}` lines ending with `event: done`. The chatbot answers even when OpenRouter is down (deterministic fallback), so an answer alone does not prove the LLM path — LLM-styled prose (markdown headings/tables) does, as does a new `llm_usage` event in `/telemetry/runs/{run_id}`.

For an LLM-layer-only check without services running:

```powershell
cd backend; .\.venv\Scripts\python.exe -m scripts.llm_smoke
```

## UI

`http://localhost:3100` — Vite dev server with HMR, so frontend edits do not need a restart. Backend code changes DO need `start_ml_factory.ps1 -Restart` (uvicorn runs without --reload).
