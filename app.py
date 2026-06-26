"""
Web UI for the Multi-Agent Data Cleaning Pipeline.

Usage:
    source .venv/bin/activate
    python app.py

Then open http://localhost:5000 in your browser.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from threading import Lock, Thread

from dotenv import load_dotenv

load_dotenv()

from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file,
)

from src.config import Config
from src.graph import build_graph
from src.utils.logging_config import setup_logging

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2 GB limit
app.config["PREFERRED_URL_SCHEME"] = "http"

setup_logging()
Config.ensure_directories()

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# In-memory job tracker
# job_id → {"status": "...", "progress": 0-100, "message": "...", ...}
_jobs: dict[str, dict] = {}
_jobs_lock = Lock()

# Auto-expire jobs older than 1 hour
_JOB_EXPIRY_SECONDS = 3600


def _cleanup_stale_jobs() -> None:
    """Remove completed/failed jobs older than _JOB_EXPIRY_SECONDS."""
    now = time.time()
    with _jobs_lock:
        stale = [
            jid for jid, job in _jobs.items()
            if job["status"] in ("complete", "error")
            and (now - job["started_at"]) > _JOB_EXPIRY_SECONDS
        ]
        for jid in stale:
            del _jobs[jid]


# Build pipeline once
_pipeline = build_graph()

# ── Error handlers ─────────────────────────────────────────────────────

@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({"error": "File too large. Maximum upload size is 2 GB."}), 413


# ── Routes ─────────────────────────────────────────────────────────────


@app.route("/favicon.ico")
def favicon():
    return "", 204

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    """Accept CSV upload and start cleaning in background."""
    _cleanup_stale_jobs()

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "No file selected"}), 400

    filename_lower = file.filename.lower()
    if not (
        filename_lower.endswith(".csv")
        or filename_lower.endswith(".parquet")
        or filename_lower.endswith(".parq")
        or filename_lower.endswith(".pq")
    ):
        return jsonify({"error": "Only CSV and Parquet files are supported"}), 400

    # Validate MIME type (accept common CSV/Parquet content types)
    allowed_mimes = {
        "text/csv", "text/plain", "application/csv",
        "application/vnd.ms-excel", "application/octet-stream",
        "application/x-parquet", "application/vnd.apache.parquet",
    }
    if file.content_type and file.content_type not in allowed_mimes:
        return jsonify({
            "error": f"Invalid content type '{file.content_type}'. Expected a CSV file."
        }), 400

    # Save uploaded file
    job_id = str(uuid.uuid4())[:8]
    filename = f"{job_id}_{file.filename}"
    filepath = UPLOAD_DIR / filename
    file.save(str(filepath))

    # Init job
    _jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "message": "Upload complete. Starting pipeline...",
        "original_name": file.filename,
        "filepath": str(filepath),
        "started_at": time.time(),
        "cleaned_path": None,
        "parquet_path": None,
        "report_path": None,
        "report": None,
        "error": None,
    }

    # Run pipeline in background thread
    thread = Thread(target=_run_pipeline, args=(job_id,), daemon=True)
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id: str):
    """Poll job status."""
    job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    return jsonify({
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
        "report": job.get("report"),
        "error": job.get("error"),
        "elapsed": round(time.time() - job["started_at"], 1),
    })


@app.route("/download/<job_id>")
def download(job_id: str):
    """Download the cleaned CSV."""
    job = _jobs.get(job_id)
    if not job or not job.get("cleaned_path"):
        return jsonify({"error": "File not ready"}), 404

    original_name = Path(job["original_name"])
    name = f"{original_name.stem}_cleaned.csv"
    return send_file(
        job["cleaned_path"],
        as_attachment=True,
        download_name=name,
        mimetype="text/csv",
    )


@app.route("/download-report/<job_id>")
def download_report(job_id: str):
    """Download the JSON quality report."""
    job = _jobs.get(job_id)
    if not job or not job.get("report_path"):
        return jsonify({"error": "Report not ready"}), 404

    original_name = Path(job["original_name"])
    name = f"{original_name.stem}_report.json"
    return send_file(
        job["report_path"],
        as_attachment=True,
        download_name=name,
        mimetype="application/json",
    )


@app.route("/download-parquet/<job_id>")
def download_parquet(job_id: str):
    """Download the cleaned Parquet file."""
    job = _jobs.get(job_id)
    if not job or not job.get("parquet_path"):
        return jsonify({"error": "Parquet file not ready"}), 404

    original_name = Path(job["original_name"])
    name = f"{original_name.stem}_cleaned.parquet"
    return send_file(
        job["parquet_path"],
        as_attachment=True,
        download_name=name,
        mimetype="application/octet-stream",
    )


# ── Pipeline Runner ────────────────────────────────────────────────────


def _run_pipeline(job_id: str) -> None:
    """Execute the cleaning pipeline and update job status."""
    job = _jobs[job_id]

    try:
        job["status"] = "running"
        job["progress"] = 10
        job["message"] = "Ingesting dataset..."

        initial_state = {
            "file_path": job["filepath"],
            "export_formats": ["csv", "parquet"],
            "cleaning_log": [],
            "validation_errors": [],
            "errors": [],
            "retry_count": 0,
            "validation_passed": False,
        }

        # Run pipeline
        job["progress"] = 20
        job["message"] = "Running agents: Schema → Quality → Cleaning → Validation..."

        final_state = _pipeline.invoke(initial_state)

        if final_state.get("errors"):
            job["status"] = "error"
            job["progress"] = 100
            job["message"] = "Pipeline failed during execution."
            job["error"] = "\n".join(final_state["errors"])
            return

        job["progress"] = 90
        job["message"] = "Generating report..."

        # Extract results
        report = final_state.get("final_report", {})
        cleaned_path = None
        parquet_path = None
        report_path = None

        # Find output files
        stem = Path(job["filepath"]).stem
        csv_out = Config.processed_data_dir / f"{stem}_cleaned.csv"
        parquet_out = Config.processed_data_dir / f"{stem}_cleaned.parquet"
        json_out = Config.reports_dir / f"{stem}_report.json"

        if csv_out.exists():
            cleaned_path = str(csv_out.resolve())
        if parquet_out.exists():
            parquet_path = str(parquet_out.resolve())
        if json_out.exists():
            report_path = str(json_out.resolve())

        # Build summary for UI
        summary = {
            "before": report.get("before", {}),
            "after": report.get("after", {}),
            "actions": report.get("actions_taken", []),
            "strategy": report.get("cleaning_strategy", "unknown"),
            "validation_passed": report.get("validation_passed", False),
            "insights": final_state.get("llm_insights", ""),
            "anomaly_analysis": final_state.get("quality_report", {}).get(
                "anomaly_analysis", ""
            ),
            "cross_column_anomalies": final_state.get("quality_report", {}).get(
                "cross_column_anomalies", []
            ),
        }

        job["status"] = "complete"
        job["progress"] = 100
        job["message"] = "Pipeline complete!"
        job["cleaned_path"] = cleaned_path
        job["parquet_path"] = parquet_path
        job["report_path"] = report_path
        job["report"] = summary

    except Exception as exc:
        job["status"] = "error"
        job["progress"] = 100
        job["message"] = f"Pipeline failed: {str(exc)}"
        job["error"] = str(exc)


# ── Main ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_kwargs = {"debug": True, "host": "0.0.0.0", "port": 5050}
    if os.getenv("ENABLE_HTTPS", "0").lower() in {"1", "true", "yes", "on"}:
        cert_path = Path("certs/cert.pem")
        key_path = Path("certs/key.pem")
        if cert_path.exists() and key_path.exists():
            run_kwargs["ssl_context"] = (str(cert_path), str(key_path))
        else:
            run_kwargs["ssl_context"] = "adhoc"
    app.run(**run_kwargs)
