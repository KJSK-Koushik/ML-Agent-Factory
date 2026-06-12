from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from ml_factory.common.artifacts import ModelArtifact
from ml_factory.common.config import get_settings


class AutoReportGenerator:
    def __init__(self, reports_dir: Path | None = None) -> None:
        self.reports_dir = reports_dir or get_settings().reports_dir
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate(self, artifact: ModelArtifact) -> Path:
        context = artifact.context()
        metric_rows = "".join(f"<tr><td>{escape(str(k))}</td><td>{v:.4f}</td></tr>" for k, v in artifact.metrics.items())
        importance_rows = "".join(
            f"<tr><td>{escape(str(item.get('feature')))}</td><td>{float(item.get('importance', 0.0)):.4f}</td></tr>"
            for item in artifact.feature_importances[:20]
        )
        cluster_html = "".join(
            f"<section><h3>Cluster {profile.get('cluster_id')}</h3><p>{escape(str(profile.get('summary')))}</p></section>"
            for profile in artifact.cluster_profiles
        )
        recommendations = artifact.quality_report.get("recommendations", []) if isinstance(artifact.quality_report, dict) else []
        html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>ML Factory Report - {escape(artifact.run_id)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 40px; color: #17202a; }}
    h1, h2 {{ color: #0f3d5e; }}
    table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
    th, td {{ border: 1px solid #d6dee6; padding: 8px; text-align: left; }}
    th {{ background: #eef5f8; }}
    .card {{ border: 1px solid #d6dee6; padding: 16px; margin: 16px 0; border-radius: 6px; }}
  </style>
</head>
<body>
  <h1>ML Factory Model Report</h1>
  <div class="card">
    <h2>Executive Summary</h2>
    <p>ML Factory trained a {escape(artifact.algorithm)} model for {escape(artifact.problem_type.value.replace("_", " "))}. The run produced a reusable artifact with preprocessing, metrics, feature schema, and explainability context captured for future inference and audit.</p>
  </div>
  <h2>Model Card</h2>
  <table>
    <tr><th>Run ID</th><td>{escape(artifact.run_id)}</td></tr>
    <tr><th>Algorithm</th><td>{escape(artifact.algorithm)}</td></tr>
    <tr><th>Problem Type</th><td>{escape(artifact.problem_type.value)}</td></tr>
    <tr><th>Training Date</th><td>{escape(artifact.training_date)}</td></tr>
    <tr><th>Dataset Hash</th><td>{escape(artifact.dataset_hash)}</td></tr>
  </table>
  <h2>Metrics</h2>
  <table><tr><th>Metric</th><th>Value</th></tr>{metric_rows}</table>
  <h2>Data Quality</h2>
  <p>Health score: {escape(str(artifact.quality_report.get("score", "n/a") if isinstance(artifact.quality_report, dict) else "n/a"))}</p>
  <ul>{"".join(f"<li>{escape(str(item))}</li>" for item in recommendations)}</ul>
  <h2>Feature Importance</h2>
  <table><tr><th>Feature</th><th>Importance</th></tr>{importance_rows}</table>
  <h2>Cluster Profiles</h2>
  {cluster_html or "<p>Not applicable.</p>"}
  <h2>Recommended Next Steps</h2>
  <ul>
    <li>Review low-confidence or high-drift prediction regions before production use.</li>
    <li>Collect more labeled data for minority classes or sparse target ranges.</li>
    <li>Schedule retraining once new production inference data is available.</li>
  </ul>
  <script type="application/json" id="model-context">{escape(str(context))}</script>
</body>
</html>"""
        path = self.reports_dir / f"{artifact.run_id}.html"
        path.write_text(html, encoding="utf-8")
        return path

