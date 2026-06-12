from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncGenerator

from ml_factory.observability.states import AgentState, EventKind, TelemetryEvent
from ml_factory.observability.store import TelemetryStore

logger = logging.getLogger("ml_factory.observability")


class TelemetryHub:
    """Single entry point: persists every event and fans it out to live SSE
    subscribers. Recording is fail-open — telemetry must never break the pipeline."""

    def __init__(self, store: TelemetryStore | None = None) -> None:
        self.store = store or TelemetryStore()
        self._subscribers: set[asyncio.Queue[TelemetryEvent]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self) -> None:
        """Capture the serving event loop so worker threads can publish safely."""
        self._loop = asyncio.get_running_loop()

    def emit(
        self,
        agent: str,
        kind: EventKind,
        *,
        run_id: str = "",
        state: AgentState | None = None,
        activity: str | None = None,
        correlation_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        try:
            event = TelemetryEvent(
                run_id=run_id,
                agent=agent,
                kind=kind,
                state=state,
                activity=activity,
                correlation_id=correlation_id,
                payload=payload or {},
            )
            self.store.record(event)
            self._publish(event)
        except Exception:
            logger.exception("telemetry emit failed (ignored)")

    def set_state(self, agent: str, state: AgentState, *, run_id: str = "", activity: str | None = None, **payload: Any) -> None:
        self.emit(agent, EventKind.state_change, run_id=run_id, state=state, activity=activity, payload=payload)

    def _publish(self, event: TelemetryEvent) -> None:
        if not self._subscribers:
            return
        loop = self._loop
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        for queue in list(self._subscribers):
            if running is not None:
                queue.put_nowait(event)
            elif loop is not None:
                loop.call_soon_threadsafe(queue.put_nowait, event)

    async def subscribe(self, run_id: str | None = None, replay: int = 100) -> AsyncGenerator[TelemetryEvent, None]:
        queue: asyncio.Queue[TelemetryEvent] = asyncio.Queue(maxsize=4096)
        self._subscribers.add(queue)
        try:
            backlog = self.store.events_for_run(run_id) if run_id else self.store.recent(replay)
            seen_up_to = backlog[-1].id if backlog else 0
            for event in backlog:
                yield event
            while True:
                event = await queue.get()
                if run_id and event.run_id != run_id:
                    continue
                if event.id is not None and seen_up_to and event.id <= seen_up_to:
                    continue
                yield event
        finally:
            self._subscribers.discard(queue)


_hub: TelemetryHub | None = None


def get_telemetry() -> TelemetryHub:
    global _hub
    if _hub is None:
        _hub = TelemetryHub()
    return _hub
