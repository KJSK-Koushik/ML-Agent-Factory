import React, { useEffect, useMemo, useRef, useState } from "react";
import { Activity, Radio, Share2 } from "lucide-react";

const AGENTS = [
  "orchestrator",
  "data_processing",
  "feature_engineering",
  "supervised_training",
  "unsupervised_training",
  "evaluation",
  "nlp",
  "chatbot",
];

const STATE_STYLES = {
  IDLE: "bg-surface-2 text-ink-subtle border-hairline",
  PLANNING: "bg-primary/10 text-primary border-primary/30",
  EXECUTING_TOOL: "bg-primary/10 text-primary-hover border-primary/40 animate-pulse",
  AWAITING_PEER_REVIEW: "bg-amber/10 text-amber border-amber/40",
  RETRYING: "bg-amber/10 text-amber border-amber/40 animate-pulse",
  SUCCESS: "bg-success/10 text-success border-success/40",
  FAILED: "bg-coral/10 text-coral border-coral/40",
};

function timeOnly(iso) {
  if (!iso) return "";
  const t = new Date(iso);
  return Number.isNaN(t.getTime()) ? "" : t.toLocaleTimeString();
}

export default function ObservabilityDashboard({ api, runId }) {
  const [agents, setAgents] = useState({});
  const [events, setEvents] = useState([]);
  const [connected, setConnected] = useState(false);
  const feedRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    fetch(`${api}/telemetry/agents`)
      .then((response) => (response.ok ? response.json() : []))
      .then((rows) => {
        if (cancelled) return;
        const map = {};
        for (const row of rows) map[row.agent] = row;
        setAgents(map);
      })
      .catch(() => {});

    const stream = new EventSource(`${api}/telemetry/stream?replay=150`);
    stream.onopen = () => setConnected(true);
    stream.onmessage = (message) => {
      let event;
      try {
        event = JSON.parse(message.data);
      } catch {
        return;
      }
      setEvents((prev) => [...prev.slice(-400), event]);
      if (event.kind === "state_change" && event.state) {
        setAgents((prev) => ({
          ...prev,
          [event.agent]: { agent: event.agent, state: event.state, activity: event.activity, run_id: event.run_id, since: event.timestamp },
        }));
      }
    };
    stream.onerror = () => setConnected(false);
    return () => {
      cancelled = true;
      stream.close();
    };
  }, [api]);

  useEffect(() => {
    if (feedRef.current) feedRef.current.scrollTop = feedRef.current.scrollHeight;
  }, [events]);

  const visibleEvents = useMemo(
    () => events.filter((event) => !runId || !event.run_id || event.run_id === runId),
    [events, runId]
  );

  const feedEvents = useMemo(
    () => visibleEvents.filter((event) => ["state_change", "activity", "llm_usage", "error"].includes(event.kind)).slice(-60),
    [visibleEvents]
  );

  const iacSpans = useMemo(() => {
    const spans = new Map();
    for (const event of visibleEvents) {
      if (!event.correlation_id) continue;
      const span = spans.get(event.correlation_id) || { correlation_id: event.correlation_id, errors: 0 };
      if (event.kind === "iac_request") {
        span.from = event.payload?.from;
        span.to = event.payload?.to;
        span.summary = event.payload?.payload_summary;
        span.started = event.timestamp;
        span.run_id = event.run_id;
      } else if (event.kind === "iac_response") {
        span.status = event.payload?.status;
        span.duration_ms = event.payload?.duration_ms;
        span.attempts = event.payload?.attempts;
        span.bytes = event.payload?.response_bytes;
      } else if (event.kind === "iac_error") {
        span.errors += 1;
        span.last_error = event.payload?.error;
      }
      spans.set(event.correlation_id, span);
    }
    return Array.from(spans.values()).slice(-20).reverse();
  }, [visibleEvents]);

  return (
    <div className="panel">
      <div className="section-title">
        <Radio size={18} /> Live Observability
        <span className={`ml-auto inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs normal-case tracking-normal ${connected ? "border-success/40 bg-success/10 text-success" : "border-coral/40 bg-coral/10 text-coral"}`}>
          <span className={`h-1.5 w-1.5 rounded-full ${connected ? "bg-success" : "bg-coral"}`} />
          {connected ? "live" : "disconnected"}
        </span>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {AGENTS.map((name) => {
          const info = agents[name];
          const state = info?.state || "IDLE";
          return (
            <div key={name} className={`rounded-md border px-3 py-2 ${STATE_STYLES[state] || STATE_STYLES.IDLE}`}>
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-medium">{name.replaceAll("_", " ")}</span>
                <span className="text-[11px] font-semibold">{state.replaceAll("_", " ")}</span>
              </div>
              <p className="mt-1 line-clamp-2 min-h-8 text-xs opacity-80">{info?.activity || "No activity yet"}</p>
              <p className="mt-1 text-[10px] opacity-60">{info?.since ? `since ${timeOnly(info.since)}` : ""}</p>
            </div>
          );
        })}
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-2">
        <div>
          <div className="section-title"><Activity size={16} /> Activity Feed</div>
          <div ref={feedRef} className="max-h-72 space-y-1.5 overflow-y-auto pr-1">
            {feedEvents.length === 0 && <p className="text-sm text-ink-subtle">Telemetry events will appear here as agents work.</p>}
            {feedEvents.map((event, index) => (
              <div key={event.id ?? index} className="rounded-md border border-hairline bg-surface-2 px-2.5 py-1.5 text-xs">
                <span className="text-ink-subtle">{timeOnly(event.timestamp)}</span>{" "}
                <span className="font-semibold text-ink">{event.agent}</span>{" "}
                {event.kind === "llm_usage" ? (
                  <span className="text-ink-subtle">
                    used <span className="font-medium text-ink">{event.payload?.model}</span> ({event.payload?.total_tokens ?? "?"} tokens)
                  </span>
                ) : (
                  <>
                    {event.state && <span className="font-medium text-primary">{event.state.replaceAll("_", " ")}</span>}{" "}
                    <span className="text-ink-subtle">{event.activity}</span>
                  </>
                )}
              </div>
            ))}
          </div>
        </div>

        <div>
          <div className="section-title"><Share2 size={16} /> Inter-Agent Communication</div>
          <div className="max-h-72 overflow-y-auto pr-1">
            {iacSpans.length === 0 && <p className="text-sm text-ink-subtle">Agent-to-agent calls will be traced here.</p>}
            <table className="w-full text-left text-xs">
              <tbody>
                {iacSpans.map((span) => (
                  <tr key={span.correlation_id} className="border-b border-hairline align-top">
                    <td className="py-1.5 pr-2 text-ink-subtle">{timeOnly(span.started)}</td>
                    <td className="py-1.5 pr-2 font-medium text-ink">
                      {span.from} → {span.to}
                      {span.last_error && <p className="font-normal text-coral">{span.last_error}</p>}
                    </td>
                    <td className="py-1.5 pr-2 text-ink-subtle">
                      {span.duration_ms != null ? `${span.duration_ms} ms` : span.errors ? "failed" : "in flight..."}
                      {span.attempts > 1 && <span className="text-amber"> ({span.attempts} attempts)</span>}
                    </td>
                    <td className="py-1.5 text-ink-subtle">{span.status ?? (span.errors ? "ERR" : "")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
