"""
Data Quality Agent — assesses the quality of the raw dataset.

All checks are statistical / generic — no hardcoded column names.

Produces a comprehensive quality_report dict covering:
    • Missing values (per-column and overall)
    • Duplicate rows
    • Outliers (IQR-based, numerical columns only)
    • Invalid format issues
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import BaseAgent
from src.config import Config
from src.llm.engine import LLMEngine
from src.state import PipelineState


class DataQualityAgent(BaseAgent):
    """Assesses data quality and produces a structured report."""

    def __init__(self) -> None:
        super().__init__()
        self._llm = LLMEngine()

    @property
    def name(self) -> str:
        return "Data Quality Agent"

    def execute(self, state: PipelineState) -> dict[str, Any]:
        df: pd.DataFrame = state["raw_data"]
        schema: dict[str, Any] = state["schema_info"]

        report: dict[str, Any] = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
        }

        # ── Missing values ─────────────────────────────────────────────
        report["missing"] = self._assess_missing(df)
        total_cells = len(df) * len(df.columns)
        total_missing = sum(v["count"] for v in report["missing"].values())
        report["overall_missing_ratio"] = (
            total_missing / total_cells if total_cells > 0 else 0.0
        )

        # ── Duplicates ─────────────────────────────────────────────────
        report["duplicates"] = int(df.duplicated().sum())
        report["duplicate_ratio"] = (
            report["duplicates"] / len(df) if len(df) > 0 else 0.0
        )

        # ── Outliers ───────────────────────────────────────────────────
        report["outliers"] = self._assess_outliers(df, schema)

        # ── Invalid formats ────────────────────────────────────────────
        report["invalid"] = self._assess_invalid(df, schema)

        # ── Cross-column anomaly detection (LLM-powered) ───────────────
        cross_col = self._llm.detect_cross_column_anomalies(df, schema)
        report["cross_column_anomalies"] = cross_col.get("anomalies", [])
        if report["cross_column_anomalies"]:
            self.logger.info(
                f"Cross-column: {len(report['cross_column_anomalies'])} "
                f"anomalies — {cross_col.get('summary', '')}"
            )

        # ── LLM anomaly analysis ───────────────────────────────────────
        anomaly_analysis = self._llm.analyze_anomalies(report)
        report["anomaly_analysis"] = anomaly_analysis

        # ── Summary logging ────────────────────────────────────────────
        self.logger.info(
            f"Missing: {report['overall_missing_ratio']:.1%} overall | "
            f"Duplicates: {report['duplicates']:,} | "
            f"Outlier columns: "
            f"{sum(1 for v in report['outliers'].values() if v['count'] > 0)}"
        )

        return {"quality_report": report}

    # ── Helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _assess_missing(df: pd.DataFrame) -> dict[str, dict]:
        """Per-column missing value counts and ratios."""
        result: dict[str, dict] = {}
        for col in df.columns:
            count = int(df[col].isna().sum())
            result[col] = {
                "count": count,
                "ratio": count / len(df) if len(df) > 0 else 0.0,
            }
        return result

    @staticmethod
    def _assess_outliers(
        df: pd.DataFrame, schema: dict[str, Any]
    ) -> dict[str, dict]:
        """IQR-based outlier detection for numerical columns."""
        result: dict[str, dict] = {}
        k = Config.outlier_iqr_multiplier

        for col, info in schema.items():
            if info["detected_type"] != "numerical":
                continue
            if col not in df.columns:
                continue
            # Skip boolean columns — quantile is not meaningful
            if pd.api.types.is_bool_dtype(df[col]):
                continue
            # Ensure column is actually numeric (not object that was
            # misclassified)
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
            series = df[col].dropna().astype(float)
            if len(series) == 0:
                result[col] = {"count": 0, "lower": None, "upper": None}
                continue

            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1

            lower = q1 - k * iqr
            upper = q3 + k * iqr

            outlier_count = int(((series < lower) | (series > upper)).sum())
            result[col] = {
                "count": outlier_count,
                "lower": round(lower, 4),
                "upper": round(upper, 4),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
            }

        return result

    @staticmethod
    def _assess_invalid(
        df: pd.DataFrame, schema: dict[str, Any]
    ) -> dict[str, list[str]]:
        """Detect format issues per column based on detected type."""
        result: dict[str, list[str]] = {}

        for col, info in schema.items():
            issues: list[str] = []
            detected = info["detected_type"]

            if detected == "datetime":
                # Check how many values fail to parse
                non_null = df[col].dropna()
                if len(non_null) > 0 and not pd.api.types.is_datetime64_any_dtype(
                    df[col]
                ):
                    parsed = pd.to_datetime(non_null, errors="coerce")
                    failures = int(parsed.isna().sum())
                    if failures > 0:
                        issues.append(
                            f"{failures} values failed datetime parsing"
                        )

            elif detected == "numerical":
                series = df[col].dropna()
                if len(series) > 0:
                    inf_count = int(np.isinf(series).sum()) if pd.api.types.is_float_dtype(series) else 0
                    if inf_count > 0:
                        issues.append(f"{inf_count} infinite values")

            elif detected == "geo":
                series = df[col].dropna()
                if len(series) > 0:
                    out_of_range = int(
                        (~series.between(-180, 180)).sum()
                    )
                    if out_of_range > 0:
                        issues.append(
                            f"{out_of_range} values outside [-180, 180]"
                        )

            if issues:
                result[col] = issues

        return result
