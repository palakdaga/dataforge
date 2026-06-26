"""
Reporting Agent — generates final output artefacts.

Produces:
    • Cleaned CSV  → data/processed/<name>_cleaned.csv
    • JSON report  → reports/<name>_report.json
    • NL summary   (via LLM or rule-based fallback)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import BaseAgent
from src.config import Config
from src.llm.engine import LLMEngine
from src.state import PipelineState


class ReportingAgent(BaseAgent):
    """Generates structured report, NL summary, and saves outputs."""

    def __init__(self) -> None:
        super().__init__()
        self._llm = LLMEngine()

    @property
    def name(self) -> str:
        return "Reporting Agent"

    def execute(self, state: PipelineState) -> dict[str, Any]:
        raw_df: pd.DataFrame = state["raw_data"]
        cleaned_df: pd.DataFrame = state["cleaned_data"]
        quality: dict[str, Any] = state.get("quality_report", {})
        log: list[str] = state.get("cleaning_log", [])
        strategy = state.get("cleaning_strategy", "standard")
        validation_passed = state.get("validation_passed", False)
        validation_errors = state.get("validation_errors", [])
        retry_count = state.get("retry_count", 0)
        errors = state.get("errors", [])
        schema: dict[str, Any] = state.get("schema_info", {})
        export_formats: list[str] = state.get(
            "export_formats", Config.export_formats
        )

        file_path = Path(state.get("file_path", "unknown.csv"))
        stem = file_path.stem

        Config.ensure_directories()

        # ── Build before / after metrics ───────────────────────────────
        before = self._compute_metrics(raw_df, quality)
        after = self._compute_metrics(cleaned_df)

        # ── LLM summary ───────────────────────────────────────────────
        llm_insights = self._llm.generate_insights(
            before_metrics=before,
            after_metrics=after,
            actions=log,
            strategy=strategy,
            validation_passed=validation_passed,
            retry_count=retry_count,
        )

        # ── Build final report dict ────────────────────────────────────
        report: dict[str, Any] = {
            "file": str(file_path.name),
            "timestamp": datetime.now().isoformat(),
            "before": before,
            "after": after,
            "cleaning_strategy": strategy,
            "actions_taken": log,
            "validation_passed": validation_passed,
            "validation_errors": validation_errors,
            "retry_count": retry_count,
            "pipeline_errors": errors,
            "llm_summary": llm_insights,
            "export_formats": export_formats,
        }

        # ── Save cleaned CSV ──────────────────────────────────────────
        csv_path = None
        if "csv" in export_formats:
            csv_path = Config.processed_data_dir / f"{stem}_cleaned.csv"
            cleaned_df.to_csv(csv_path, index=False)
            self.logger.info(f"Saved cleaned CSV → {csv_path}")

        # ── Save cleaned Parquet ──────────────────────────────────────
        parquet_path = None
        if "parquet" in export_formats:
            try:
                parquet_path = Config.processed_data_dir / f"{stem}_cleaned.parquet"
                parquet_df = self._apply_schema_types(cleaned_df.copy(), schema)
                parquet_df.to_parquet(parquet_path, index=False, engine="pyarrow")
                self.logger.info(f"Saved cleaned Parquet → {parquet_path}")
            except Exception as e:
                self.logger.warning(f"Failed to save Parquet file: {e}")
                parquet_path = None

        # ── Save JSON report ──────────────────────────────────────────
        report_path = Config.reports_dir / f"{stem}_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        self.logger.info(f"Saved report     → {report_path}")

        # ── Print summary to console ──────────────────────────────────
        self._print_summary(before, after, strategy, validation_passed,
                            retry_count, csv_path, parquet_path, report_path)

        return {
            "final_report": report,
            "llm_insights": llm_insights,
        }

    # ── Helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _compute_metrics(
        df: pd.DataFrame,
        quality_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute summary metrics for a DataFrame."""
        total_cells = len(df) * len(df.columns) if len(df.columns) > 0 else 1
        total_missing = int(df.isna().sum().sum())
        return {
            "rows": len(df),
            "columns": len(df.columns),
            "missing_ratio": total_missing / total_cells,
            "duplicates": int(df.duplicated().sum()),
            "outlier_columns": (
                sum(
                    1 for v in quality_report.get("outliers", {}).values()
                    if v.get("count", 0) > 0
                )
                if quality_report
                else 0
            ),
        }

    @staticmethod
    def _print_summary(
        before: dict, after: dict,
        strategy: str, passed: bool,
        retries: int,
        csv_path: Path | None, parquet_path: Path | None,
        report_path: Path,
    ) -> None:
        """Pretty-print pipeline summary to console."""
        print("\n")
        print("🚀 Multi-Agent Data Cleaning Pipeline")
        print("━" * 50)
        print(f"📊 Results:")
        print(f"   {'':18s} {'Before':>10s} → {'After':>10s}")
        print(f"   {'Rows':<18s} {before['rows']:>10,} → {after['rows']:>10,}")
        print(
            f"   {'Missing':<18s} {before['missing_ratio']:>10.1%} → "
            f"{after['missing_ratio']:>10.1%}"
        )
        print(
            f"   {'Duplicates':<18s} {before['duplicates']:>10,} → "
            f"{after['duplicates']:>10,}"
        )
        print()
        print(f"🔧 Strategy:    {strategy}")
        print(f"🔄 Retries:     {retries}")
        print(f"{'✅' if passed else '❌'} Validation:  {'PASSED' if passed else 'FAILED'}")
        print()
        print(f"📁 Outputs:")
        if csv_path:
            print(f"   Cleaned CSV:     {csv_path}")
        if parquet_path:
            print(f"   Cleaned Parquet: {parquet_path}")
        print(f"   Report:          {report_path}")
        print("━" * 50)
        print()

    @staticmethod
    def _apply_schema_types(
        df: pd.DataFrame, schema: dict[str, Any]
    ) -> pd.DataFrame:
        """
        Apply detected schema types to DataFrame columns before Parquet export.

        This ensures the Parquet file preserves rich type metadata
        (datetime, categorical, etc.) rather than storing everything
        as generic objects.
        """
        for col, info in schema.items():
            if col not in df.columns:
                continue
            detected = info.get("detected_type", "")

            if detected == "datetime":
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    df[col] = pd.to_datetime(df[col], errors="coerce")

            elif detected == "categorical":
                df[col] = df[col].astype("category")

        return df

