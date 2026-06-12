# Pipeline Progress and Timeout Fix Report

## Error Seen

The UI showed:

```text
Pipeline stopped before completion: POST http://localhost:8103/train failed after 3 attempts
```

This happened on the Bengaluru housing regression dataset during the supervised training phase.

## Root Cause

The supervised trainer was still running and eventually produced a `model.pkl`, but the orchestrator HTTP client stopped waiting too early.

Evidence:

- The run directory contained `model.pkl`.
- `supervised_training.out.log` showed `/train` eventually returned `200 OK`.
- The orchestrator had already given up after retrying the `/train` request.

In plain terms: training was slow, not dead. The orchestrator timed out first, so the UI received a failure.

## Backend Fix

Updated `backend/ml_factory/orchestration/runtime.py`:

- Increased orchestrator inter-agent timeout from `180s` to `900s`.
- Added dynamic supervised-training ETA based on processed row count, feature count, and HPO trial count.
- The Bengaluru-style dataset now gets a minute-scale training estimate instead of a short generic estimate.

## Visual Progress Fix

Updated `frontend/src/main.jsx` and `frontend/src/styles.css`:

- Added epoch-style training bars.
- Each block represents one model-selection / hyperparameter trial.
- The active block is highlighted.
- Completed trial blocks are filled.
- Pending trial blocks stay empty.
- The UI also shows current phase, elapsed time, ETA, current trial / total trials, and rework pass.

## Important Terminology

This system trains classical tabular ML models, not neural networks. So technically these are not neural-network epochs.

The UI now shows them in an epoch-style layout because that is the right user experience: users see visible training progress instead of a frozen screen.

## UI Cleanup

Failed runs no longer show `Open Report` or `PKL` buttons unless the final result actually contains a report path or artifact path.

## Verification

Commands run:

```powershell
python -m compileall backend
python -m pytest
npm run build
```

Results:

- Backend compile passed
- Unit tests passed: `6 passed`
- Frontend build passed
- All backend agents healthy on ports `8100-8106`

SSE smoke test confirmed `train_supervised` emits trial progress:

```text
TRAIN_PROGRESS (2, 40, 74.5, 72.5)
TRAIN_PROGRESS (3, 40, 74.5, 70.5)
TRAIN_PROGRESS (4, 40, 74.5, 68.5)
```
