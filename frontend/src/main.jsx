import React, { useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { Activity, Bot, CheckCircle2, Clock3, Database, Download, GitBranch, MessageSquare, Play, TimerReset, UploadCloud, XCircle } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import ObservabilityDashboard from "./components/ObservabilityDashboard.jsx";
import EvaluationCard from "./components/EvaluationCard.jsx";
import "./styles.css";

const API = import.meta.env.VITE_API_URL || "http://localhost:8100";
const NODES = ["classify", "data_processing", "feature_engineering", "nlp_processing", "train_supervised", "train_unsupervised", "evaluate", "finalize"];

function App() {
  const [files, setFiles] = useState([]);
  const [problem, setProblem] = useState("predict which customers will churn next month");
  const [target, setTarget] = useState("");
  const [runId, setRunId] = useState("");
  const [events, setEvents] = useState([]);
  const [result, setResult] = useState(null);
  const [registry, setRegistry] = useState([]);
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const latestByNode = useMemo(() => {
    const map = {};
    for (const event of events) map[event.node] = event;
    return map;
  }, [events]);

  async function refreshRegistry() {
    try {
      const response = await fetch(`${API}/registry`);
      if (!response.ok) throw new Error(`Registry request failed with HTTP ${response.status}`);
      setRegistry(await response.json());
      setError("");
    } catch (err) {
      setError(`Cannot reach ML Factory backend at ${API}. ${err.message}`);
    }
  }

  async function startRun() {
    if (!files.length || !problem.trim()) return;
    setBusy(true);
    setError("");
    setNotice("");
    const form = new FormData();
    for (const file of files) form.append("files", file);
    form.append("problem_statement", problem);
    if (target.trim()) form.append("target_column", target.trim());
    try {
      const response = await fetch(`${API}/runs`, { method: "POST", body: form });
      if (response.status === 409) {
        let detail = {};
        try {
          detail = (await response.json()).detail || {};
        } catch {
          // keep the generic notice if the body is not JSON
        }
        setNotice(detail.message || "This exact pipeline is already in progress — it was not restarted.");
        if (detail.run_id && detail.run_id !== runId) {
          // e.g. after a page reload: re-attach to the in-flight run instead of starting over
          setRunId(detail.run_id);
          connectEvents(detail.run_id);
        }
        return;
      }
      if (!response.ok) {
        const text = await response.text();
        throw new Error(text || `HTTP ${response.status}`);
      }
      const payload = await response.json();
      setEvents([]);
      setResult(null);
      setRunId(payload.run_id);
      connectEvents(payload.run_id);
    } catch (err) {
      setError(`Start Pipeline failed. Make sure backend agents are running on ${API}. ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  function connectEvents(id) {
    const stream = new EventSource(`${API}/runs/${id}/events`);
    stream.onmessage = (message) => {
      const event = JSON.parse(message.data);
      setEvents((prev) => [...prev, event]);
      if (event.event_type === "verdict") {
        setResult(event.payload);
        refreshRegistry();
        stream.close();
      }
    };
    for (const eventName of ["node_started", "node_progress", "node_completed", "rework_triggered", "verdict"]) {
      stream.addEventListener(eventName, (message) => {
        const event = JSON.parse(message.data);
        setEvents((prev) => [...prev, event]);
        if (event.event_type === "verdict") {
          setResult(event.payload);
          refreshRegistry();
          stream.close();
        }
      });
    }
    stream.onerror = () => {
      setError(`Pipeline event stream disconnected. Check that the orchestrator at ${API} is still running.`);
      stream.close();
    };
  }

  async function sendChat() {
    if (!runId || !chatInput.trim()) return;
    const next = [...chatMessages, { role: "user", content: chatInput }];
    setChatMessages(next);
    setChatInput("");
    try {
      const response = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId, message: chatInput, history: next, stream: true })
      });
      if (!response.ok || !response.body) throw new Error(`Chat request failed with HTTP ${response.status}`);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let assistant = "";
      let buffer = "";
      setChatMessages((prev) => [...prev, { role: "assistant", content: "" }]);
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop(); // an SSE line can be split across network chunks; keep the tail
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const raw = line.slice(6).trim();
          if (!raw || raw === "{}") continue;
          try {
            const payload = JSON.parse(raw);
            assistant += payload.chunk || "";
          } catch {
            // ignore malformed keepalive/partial lines instead of aborting the chat
          }
        }
        setChatMessages((prev) => prev.map((item, index) => (index === prev.length - 1 ? { ...item, content: assistant } : item)));
      }
    } catch (err) {
      setChatMessages((prev) => [...prev, { role: "assistant", content: `I could not reach the model chat service. ${err.message}` }]);
    }
  }

  const qualityEvent = events.find((event) => event.node === "data_processing" && event.event_type === "node_completed");
  const trainingEvent = [...events].reverse().find((event) => event.node.startsWith("train") && event.event_type === "node_completed");
  const evaluationEvent = [...events].reverse().find((event) => event.node === "evaluate");
  const activeProgressEvent = [...events].reverse().find((event) => ["node_progress", "node_started", "rework_triggered"].includes(event.event_type));
  const importances = trainingEvent?.payload?.feature_importances || [];
  const clusterProfiles = trainingEvent?.payload?.cluster_profiles || [];

  return (
    <main className="min-h-screen bg-canvas text-ink">
      <header className="sticky top-0 z-10 border-b border-hairline bg-canvas/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <span className="grid h-8 w-8 place-items-center rounded-md bg-primary font-semibold text-white">ML</span>
            <div>
              <h1 className="text-xl font-semibold tracking-tight text-ink">ML Factory</h1>
              <p className="text-sm text-ink-subtle">Autonomous CSV-to-model agents with artifact-grounded chat</p>
            </div>
          </div>
          <button className="icon-button" onClick={refreshRegistry} title="Refresh registry">
            <Database size={18} />
          </button>
        </div>
      </header>

      <section className="mx-auto max-w-7xl px-6 pb-2 pt-14">
        <p className="eyebrow mb-4">ML Agent Factory</p>
        <h2 className="display-xl max-w-3xl text-ink">
          From raw CSV to a model you can <span className="text-primary">question</span>.
        </h2>
        <p className="mt-6 max-w-2xl text-lg leading-relaxed text-ink-muted">
          A swarm of autonomous agents profiles your data, engineers features, trains and peer-reviews
          a model, then hands you an artifact-grounded assistant to interrogate the results.
        </p>
      </section>

      <section className="mx-auto grid max-w-7xl gap-5 px-6 py-6 lg:grid-cols-[380px_1fr]">
        <aside className="panel">
          <div className="section-title"><UploadCloud size={18} /> New Run</div>
          <label className="field-label">CSV files</label>
          <input className="file-input" type="file" multiple accept=".csv" onChange={(event) => setFiles(Array.from(event.target.files || []))} />
          <label className="field-label">Problem statement</label>
          <textarea className="text-input min-h-28" value={problem} onChange={(event) => setProblem(event.target.value)} />
          <label className="field-label">Target column</label>
          <input className="text-input" value={target} onChange={(event) => setTarget(event.target.value)} placeholder="Optional" />
          <button className="primary-button" onClick={startRun} disabled={busy || !files.length}>
            <Play size={17} /> {busy ? "Starting..." : "Start Pipeline"}
          </button>
          {runId && <p className="mt-3 break-all text-xs text-steel">Run ID: {runId}</p>}
          {notice && <p className="notice-box">{notice}</p>}
          {error && <p className="error-box">{error}</p>}
        </aside>

        <section className="space-y-5">
          <ProgressConsole event={activeProgressEvent} result={result} />
          <ObservabilityDashboard api={API} runId={runId} />
          <PipelineGraph latestByNode={latestByNode} />
          <div className="grid gap-5 xl:grid-cols-2">
            <QualityCard report={qualityEvent?.payload?.quality_report} />
            <ResultCard result={result} evaluation={evaluationEvent?.payload} runId={runId} error={error} />
          </div>
          <EvaluationCard api={API} runId={runId} result={result} />
          <Dashboard importances={importances} clusters={clusterProfiles} />
          <ChatPanel runId={runId} messages={chatMessages} input={chatInput} setInput={setChatInput} send={sendChat} result={result} />
          <RegistryTable rows={registry} />
        </section>
      </section>
    </main>
  );
}

function PipelineGraph({ latestByNode }) {
  return (
    <div className="panel">
      <div className="section-title"><GitBranch size={18} /> Live Pipeline</div>
      <div className="node-grid">
        {NODES.map((node) => {
          const event = latestByNode[node];
          const active = event?.event_type === "node_started";
          const progressing = event?.event_type === "node_progress";
          const failed = event?.event_type === "rework_triggered";
          const done = event?.event_type === "node_completed" || event?.event_type === "verdict";
          const pct = Math.round((event?.payload?.progress_pct || 0) * 100);
          return (
            <div key={node} className={`node ${active || progressing ? "active" : ""} ${done ? "done" : ""} ${failed ? "failed" : ""}`}>
              {done ? <CheckCircle2 size={16} /> : failed ? <XCircle size={16} /> : <Activity size={16} />}
              <span>{node.replaceAll("_", " ")}</span>
              {progressing && <small>{pct}%</small>}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function ProgressConsole({ event, result }) {
  if (result) {
    const failed = result.verdict && result.verdict !== "pass";
    return (
      <div className={`progress-console ${failed ? "failed" : "done"}`}>
        <div className="progress-header">
          {failed ? <XCircle size={18} /> : <CheckCircle2 size={18} />}
          <div>
            <strong>{failed ? "Pipeline stopped" : "Pipeline complete"}</strong>
            <p>{result.message}</p>
          </div>
        </div>
      </div>
    );
  }
  if (!event || event.event_type === "rework_triggered") {
    return (
      <div className="progress-console">
        <div className="progress-header">
          <Clock3 size={18} />
          <div>
            <strong>Waiting for pipeline activity</strong>
            <p>Upload a CSV and start the pipeline to see live phase, ETA, and training progress.</p>
          </div>
        </div>
      </div>
    );
  }
  const payload = event.payload || {};
  const pct = Math.max(2, Math.min(96, Math.round((payload.progress_pct || 0.02) * 100)));
  const unitLabel = payload.unit_label || "steps";
  const currentUnit = payload.current_unit || 1;
  const totalUnits = payload.total_units || 1;
  const phase = payload.phase_label || event.node.replaceAll("_", " ");
  return (
    <div className="progress-console">
      <div className="progress-header">
        <TimerReset size={18} />
        <div>
          <strong>{phase}</strong>
          <p>{payload.status_message || "The agent is working in the background."}</p>
        </div>
      </div>
      <div className="progress-bar" aria-label="Pipeline progress">
        <span style={{ width: `${pct}%` }}></span>
      </div>
      <div className="progress-stats">
        <span>{pct}% phase estimate</span>
        <span>Elapsed {formatDuration(payload.elapsed_seconds || 0)}</span>
        <span>ETA {formatDuration(payload.eta_seconds || 0)}</span>
        <span>{unitLabel}: {currentUnit}/{totalUnits}</span>
        {payload.attempt > 0 && <span>Rework pass: {payload.attempt}</span>}
      </div>
      {event.node.startsWith("train") && (
        <>
          <TrainingBars current={currentUnit} total={totalUnits} />
          <p className="progress-note">
            Epoch-style view: each block represents one model-selection / hyperparameter trial. This project trains tabular ML models, so these are HPO trials rather than neural-network epochs.
          </p>
        </>
      )}
    </div>
  );
}

function TrainingBars({ current, total }) {
  const safeTotal = Math.max(1, Math.min(total || 1, 80));
  const safeCurrent = Math.max(0, Math.min(current || 0, safeTotal));
  return (
    <div className="epoch-panel">
      <div className="epoch-header">
        <span>Training trial bars</span>
        <strong>{safeCurrent}/{safeTotal}</strong>
      </div>
      <div className="epoch-bars" style={{ gridTemplateColumns: `repeat(${Math.min(safeTotal, 40)}, minmax(6px, 1fr))` }}>
        {Array.from({ length: safeTotal }).map((_, index) => {
          const number = index + 1;
          const state = number < safeCurrent ? "complete" : number === safeCurrent ? "active" : "pending";
          return <span key={number} className={state} title={`Trial ${number}`} />;
        })}
      </div>
    </div>
  );
}

function formatDuration(seconds) {
  const safe = Math.max(0, Math.round(seconds || 0));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return mins ? `${mins}m ${secs}s` : `${secs}s`;
}

function QualityCard({ report }) {
  const missingRows = report ? Object.entries(report.missing_pct_by_column || {}).slice(0, 8) : [];
  return (
    <div className="panel">
      <div className="section-title"><Activity size={18} /> Data Quality</div>
      {report ? (
        <>
          <div className="score-row"><span>Health score</span><strong>{report.score}</strong></div>
          <div className="mini-bars">
            {missingRows.map(([column, value]) => <div key={column}><span>{column}</span><meter min="0" max="100" value={value}></meter></div>)}
          </div>
          <ul className="recommendations">{(report.recommendations || []).map((item) => <li key={item}>{item}</li>)}</ul>
        </>
      ) : <p className="empty">Quality scorecard appears after data processing.</p>}
    </div>
  );
}

function ResultCard({ result, evaluation, runId, error }) {
  return (
    <div className="panel">
      <div className="section-title"><CheckCircle2 size={18} /> Model Report Card</div>
      {error ? (
        <p className="error-box">{error}</p>
      ) : result ? (
        <>
          <div className={`verdict ${result.verdict === "pass" ? "pass" : "fail"}`}>{result.verdict}</div>
          <p className="text-sm text-steel">{result.message}</p>
          <MetricList metrics={result.metrics} />
          <div className="button-row">
            {result.report_path && <a className="secondary-button" href={`${API}/reports/${runId}`} target="_blank" rel="noreferrer">Open Report</a>}
            {result.artifact_path && <a className="secondary-button" href={`${API}/artifacts/${runId}/download`}><Download size={16} /> PKL</a>}
          </div>
        </>
      ) : evaluation ? (
        <p className="text-sm text-steel">{evaluation.message}</p>
      ) : <p className="empty">Results appear after evaluation.</p>}
    </div>
  );
}

function Dashboard({ importances, clusters }) {
  return (
    <div className="panel">
      <div className="section-title"><Activity size={18} /> Results Dashboard</div>
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="chart-box">
          <h3>Feature Importances</h3>
          {importances.length ? (
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={importances.slice(0, 12)} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#23252a" />
                <XAxis type="number" stroke="#8a8f98" tick={{ fill: "#8a8f98", fontSize: 12 }} />
                <YAxis dataKey="feature" type="category" width={120} stroke="#8a8f98" tick={{ fill: "#8a8f98", fontSize: 12 }} />
                <Tooltip
                  cursor={{ fill: "rgba(94,106,210,0.08)" }}
                  contentStyle={{ background: "#141516", border: "1px solid #23252a", borderRadius: 8, color: "#f7f8f8" }}
                  labelStyle={{ color: "#d0d6e0" }}
                />
                <Bar dataKey="importance">{importances.slice(0, 12).map((_, index) => <Cell key={index} fill={index % 2 ? "#5e6ad2" : "#828fff"} />)}</Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : <p className="empty">Importance data appears for supervised models.</p>}
        </div>
        <div className="cluster-list">
          <h3>Cluster Profiles</h3>
          {clusters.length ? clusters.map((cluster) => (
            <article key={cluster.cluster_id} className="cluster-card">
              <strong>Cluster {cluster.cluster_id}</strong>
              <p>{cluster.summary}</p>
            </article>
          )) : <p className="empty">Cluster cards appear for unsupervised runs.</p>}
        </div>
      </div>
    </div>
  );
}

function ChatPanel({ runId, messages, input, setInput, send, result }) {
  return (
    <div className="panel split">
      <div className="report-side">
        <div className="section-title"><Bot size={18} /> Decision Assistant</div>
        <p className="text-sm text-steel">Ask business questions in normal language. The assistant runs the saved model, cites evaluation metrics, explains uncertainty, and tells you what decision the answer can support.</p>
        {result && <MetricList metrics={result.metrics} />}
        <div className="chat-examples">
          <span>Try</span>
          <button onClick={() => setInput("Location: Whitefield, Size: 3 BHK, Sqft: 1500. What is the estimated price?")} disabled={!runId}>Price estimate</button>
          <button onClick={() => setInput("What are the main drivers behind this prediction?")} disabled={!runId}>Main drivers</button>
          <button onClick={() => setInput("Can this model help me make a better decision?")} disabled={!runId}>Decision use</button>
        </div>
      </div>
      <div className="chat-side">
        <div className="section-title"><MessageSquare size={18} /> Model Chat</div>
        <div className="chat-log">
          {messages.map((message, index) => <div key={index} className={`bubble ${message.role}`}>{message.content}</div>)}
        </div>
        <div className="chat-input-row">
          <input className="text-input" value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => event.key === "Enter" && send()} placeholder="Example: Location: Whitefield, Size: 3 BHK, Sqft: 1500" disabled={!runId} />
          <button className="primary-button compact" onClick={send} disabled={!runId}>Send</button>
        </div>
      </div>
    </div>
  );
}

function MetricList({ metrics = {} }) {
  return <dl className="metric-list">{Object.entries(metrics).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{Number(value).toFixed(4)}</dd></div>)}</dl>;
}

function RegistryTable({ rows }) {
  return (
    <div className="panel">
      <div className="section-title"><Database size={18} /> Experiment Registry</div>
      {rows.length ? (
        <div className="table-wrap">
          <table>
            <thead><tr><th>Run</th><th>Problem</th><th>Algorithm</th><th>Metrics</th><th>Production</th></tr></thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.run_id}>
                  <td>{row.run_id.slice(0, 10)}</td>
                  <td>{row.problem_type}</td>
                  <td>{row.algorithm}</td>
                  <td>{Object.entries(row.metrics || {}).slice(0, 3).map(([key, value]) => `${key}: ${Number(value).toFixed(3)}`).join(", ")}</td>
                  <td>{row.is_production ? "yes" : "no"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : <p className="empty">No registry rows loaded yet.</p>}
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
