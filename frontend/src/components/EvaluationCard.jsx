import React, { useEffect, useState } from "react";
import { Gauge } from "lucide-react";

const DIMENSION_LABELS = {
  task_completion: "Task Completion",
  execution_accuracy: "Execution Accuracy",
  semantic_alignment: "Semantic Alignment",
  latency: "Latency",
  cost_efficiency: "Cost Efficiency",
};

const GRADE_STYLES = {
  excellent: "bg-success/10 text-success border-success/40",
  good: "bg-primary/10 text-primary border-primary/30",
  acceptable: "bg-amber/10 text-amber border-amber/40",
  needs_attention: "bg-coral/10 text-coral border-coral/40",
};

export default function EvaluationCard({ api, runId, result }) {
  const [record, setRecord] = useState(null);

  useEffect(() => {
    if (!runId || !result) {
      setRecord(null);
      return;
    }
    let cancelled = false;
    let attempts = 0;
    // The post-run evaluation includes an LLM judge call, so poll briefly.
    const poll = async () => {
      attempts += 1;
      try {
        const response = await fetch(`${api}/evaluations/${runId}`);
        if (response.ok) {
          const records = await response.json();
          const runRecord = records.filter((item) => item.subject === "pipeline_run").pop();
          if (runRecord && !cancelled) {
            setRecord(runRecord);
            return;
          }
        }
      } catch {
        // backend briefly unavailable; keep polling
      }
      if (!cancelled && attempts < 15) setTimeout(poll, 4000);
    };
    poll();
    return () => {
      cancelled = true;
    };
  }, [api, runId, result]);

  if (!result) return null;

  return (
    <div className="panel">
      <div className="section-title">
        <Gauge size={18} /> Quality Score
        {record && (
          <span className={`ml-auto rounded-full border px-2.5 py-0.5 text-xs font-semibold normal-case ${GRADE_STYLES[record.grade] || GRADE_STYLES.acceptable}`}>
            {(record.composite * 100).toFixed(0)} / 100 - {record.grade.replaceAll("_", " ")}
          </span>
        )}
      </div>
      {!record && <p className="text-sm text-ink-subtle">Scoring this run (heuristics + LLM judge)...</p>}
      {record && (
        <div className="space-y-2">
          {Object.entries(record.scores).map(([dimension, value]) => (
            <div key={dimension} className="flex items-center gap-3 text-sm">
              <span className="w-44 shrink-0 text-ink-subtle">{DIMENSION_LABELS[dimension] || dimension}</span>
              <div className="h-2 flex-1 overflow-hidden rounded-full bg-surface-3">
                <div
                  className={`h-full rounded-full ${value >= 0.75 ? "bg-success" : value >= 0.5 ? "bg-amber" : "bg-coral"}`}
                  style={{ width: `${Math.round(value * 100)}%` }}
                />
              </div>
              <span className="w-10 text-right font-medium text-ink">{(value * 100).toFixed(0)}</span>
            </div>
          ))}
          {record.details?.judge_reasoning && (
            <p className="mt-2 text-xs text-ink-subtle">Judge: {record.details.judge_reasoning}</p>
          )}
        </div>
      )}
    </div>
  );
}
