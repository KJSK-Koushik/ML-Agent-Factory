from __future__ import annotations

import asyncio

from ml_factory.observability.states import AgentState, EventKind, TelemetryEvent
from ml_factory.observability.store import TelemetryStore
from ml_factory.observability.tracker import TelemetryHub


def make_store(tmp_path) -> TelemetryStore:
    return TelemetryStore(db_path=tmp_path / "telemetry.sqlite3")


def test_store_records_and_snapshots_state(tmp_path):
    store = make_store(tmp_path)
    event = store.record(
        TelemetryEvent(run_id="r1", agent="data_processing", kind=EventKind.state_change, state=AgentState.executing_tool, activity="cleaning")
    )
    assert event.id == 1
    snapshot = store.agent_snapshot()
    assert snapshot == [
        {"agent": "data_processing", "state": "EXECUTING_TOOL", "activity": "cleaning", "run_id": "r1", "since": event.timestamp}
    ]


def test_store_filters_by_run_and_orders_recent(tmp_path):
    store = make_store(tmp_path)
    for run in ("r1", "r2", "r1"):
        store.record(TelemetryEvent(run_id=run, agent="orchestrator", kind=EventKind.activity, activity=f"task for {run}"))
    r1_events = store.events_for_run("r1")
    assert [event.run_id for event in r1_events] == ["r1", "r1"]
    assert [event.id for event in store.recent(10)] == [1, 2, 3]


def test_store_roundtrips_payload_and_state(tmp_path):
    store = make_store(tmp_path)
    store.record(
        TelemetryEvent(run_id="r1", agent="orchestrator", kind=EventKind.iac_response, correlation_id="abc", payload={"duration_ms": 12.5})
    )
    loaded = store.events_for_run("r1")[0]
    assert loaded.payload == {"duration_ms": 12.5}
    assert loaded.correlation_id == "abc"
    assert loaded.state is None


def test_hub_emit_is_fail_open(tmp_path):
    hub = TelemetryHub(store=make_store(tmp_path))
    hub.store.record = lambda event: (_ for _ in ()).throw(RuntimeError("disk full"))  # type: ignore[assignment]
    hub.emit("orchestrator", EventKind.activity, activity="should not raise")


def test_hub_subscriber_receives_backlog_then_live(tmp_path):
    hub = TelemetryHub(store=make_store(tmp_path))
    hub.emit("orchestrator", EventKind.state_change, run_id="r1", state=AgentState.planning, activity="old")

    async def scenario():
        received = []
        subscription = hub.subscribe(run_id="r1")
        received.append(await anext(subscription))
        hub.bind_loop()
        hub.emit("orchestrator", EventKind.state_change, run_id="r1", state=AgentState.success, activity="new")
        received.append(await asyncio.wait_for(anext(subscription), timeout=2.0))
        await subscription.aclose()
        return received

    first, second = asyncio.run(scenario())
    assert first.activity == "old"
    assert second.activity == "new"
    assert second.state == AgentState.success
