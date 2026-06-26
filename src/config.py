"""
Pipeline configuration — all tuneable parameters in one place.

Every magic number, threshold, and path lives here.
Override via constructor or environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PipelineConfig:
    """Central configuration for the data cleaning pipeline."""

    # ── Cleaning Thresholds ────────────────────────────────────────────
    # Overall missing ratio that triggers advanced (LLM-driven) cleaning
    missing_threshold: float = 0.15

    # IQR multiplier for outlier fences: [Q1 - k*IQR, Q3 + k*IQR]
    outlier_iqr_multiplier: float = 1.5

    # Columns with missing ratio above this are dropped in advanced mode
    high_missing_column_drop: float = 0.50

    # ── Schema Detection ───────────────────────────────────────────────
    # If unique_values / total_rows < this → categorical
    categorical_cardinality_ratio: float = 0.05

    # If >80 % of values parse as datetime → datetime column
    datetime_parse_success_ratio: float = 0.80

    # ── Validation (post-clean quality gates) ──────────────────────────
    max_missing_ratio: float = 0.01       # must be below 1 %
    max_duplicate_ratio: float = 0.0      # zero duplicates
    max_row_loss_ratio: float = 0.50      # fail if >50 % rows lost

    # ── Performance ────────────────────────────────────────────────────
    sample_size: int = 200_000            # max rows to process
    chunk_size: int = 50_000              # chunk size for reading

    # ── Self-Healing ───────────────────────────────────────────────────
    max_retry_attempts: int = 2

    # ── Paths ──────────────────────────────────────────────────────────
    raw_data_dir: Path = field(default_factory=lambda: Path("data/raw"))
    processed_data_dir: Path = field(default_factory=lambda: Path("data/processed"))
    reports_dir: Path = field(default_factory=lambda: Path("reports"))
    logs_dir: Path = field(default_factory=lambda: Path("logs"))

    # ── Export Formats ──────────────────────────────────────────────────
    export_formats: list[str] = field(default_factory=lambda: ["csv", "parquet"])

    # ── LLM ────────────────────────────────────────────────────────────
    groq_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = 0.0
    llm_max_retries: int = 2

    def ensure_directories(self) -> None:
        """Create all output directories if they don't exist."""
        for d in (self.raw_data_dir, self.processed_data_dir,
                  self.reports_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)


# ── Singleton ──────────────────────────────────────────────────────────
Config = PipelineConfig()
