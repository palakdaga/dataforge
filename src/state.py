"""
Pipeline state definition — the shared state object passed between
all agents via LangGraph.

Convention:
    • Each agent reads what it needs, returns only the keys it updates.
    • raw_data / cleaned_data are pd.DataFrames (typed as Any for
      TypedDict compatibility).
    • List fields (cleaning_log, validation_errors, errors) are
      append-only.
"""

from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd


class PipelineState(TypedDict, total=False):
    """
    Shared mutable state for the LangGraph cleaning pipeline.

    ``total=False`` makes every key optional so that agents only need
    to return the keys they modify.
    """

    # ── Input ──────────────────────────────────────────────────────────
    file_path: str                       # Path to the input CSV
    export_formats: list[str]            # E.g. ["csv", "parquet"]
    encoding: str                        # Detected file encoding

    # ── Data ───────────────────────────────────────────────────────────
    raw_data: pd.DataFrame               # Original loaded data
    cleaned_data: pd.DataFrame           # Cleaned data in progress

    # ── Schema ─────────────────────────────────────────────────────────
    # {col_name: {"dtype": str, "detected_type": str, "null_count": int,
    #             "unique_count": int, "unique_ratio": float,
    #             "sample_values": list}}
    schema_info: dict[str, Any]

    # ── Quality ────────────────────────────────────────────────────────
    # {"total_rows": int, "total_columns": int,
    #  "missing": {col: {"count": int, "ratio": float}},
    #  "overall_missing_ratio": float,
    #  "duplicates": int, "duplicate_ratio": float,
    #  "outliers": {col: {"count": int, "lower": float, "upper": float}},
    #  "invalid": {col: [str, ...]}}
    quality_report: dict[str, Any]

    # ── Cleaning ───────────────────────────────────────────────────────
    cleaning_strategy: str               # "standard" | "advanced" | "alternative"
    cleaning_log: list[str]              # append-only action log

    # ── Validation ─────────────────────────────────────────────────────
    validation_passed: bool
    validation_errors: list[str]
    retry_count: int

    # ── Output ─────────────────────────────────────────────────────────
    final_report: dict[str, Any]
    llm_insights: str

    # ── LLM Intelligence ───────────────────────────────────────────────
    llm_strategy_reasoning: str          # Why the LLM chose this strategy
    llm_healing_fixes: dict[str, Any]    # LLM-recommended fixes on retry
    anomaly_analysis: str                # LLM contextual anomaly narrative
    cross_column_anomalies: list[Any]    # Cross-column logical anomalies

    # ── Errors ─────────────────────────────────────────────────────────
    errors: list[str]                    # append-only error log
