"""
Ingestion Agent — loads any CSV file into the pipeline.

Responsibilities:
    • Validate file existence and readability
    • Auto-detect encoding
    • Sample large files to stay within memory budget
    • Handle malformed rows gracefully
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.agents.base import BaseAgent
from src.state import PipelineState
from src.utils.chunking import read_csv_smart


class IngestionAgent(BaseAgent):
    """Loads CSV data into the pipeline state."""

    @property
    def name(self) -> str:
        return "Ingestion Agent"

    def execute(self, state: PipelineState) -> dict[str, Any]:
        file_path = state.get("file_path", "")

        # ── Validate path ──────────────────────────────────────────────
        if not file_path:
            raise ValueError("No file_path provided in state")

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not path.is_file():
            raise ValueError(f"Not a file: {path}")

        suffix = path.suffix.lower()
        supported_suffixes = {".csv", ".parquet", ".parq", ".pq"}
        if suffix not in supported_suffixes:
            raise ValueError(f"Expected a CSV or Parquet file, got: {path.suffix}")

        size_bytes = path.stat().st_size
        size_gb = size_bytes / (1024 ** 3)
        if size_gb > 1.0:
            self.logger.warning(
                f"File is very large ({size_gb:.2f} GB). "
                f"Ingestion will heavily sample the data."
            )

        # ── Load data ─────────────────────────────────────────────────
        if suffix == ".csv":
            df, encoding = read_csv_smart(path)
        else:
            try:
                df = pd.read_parquet(path, engine="pyarrow")
            except ImportError:
                df = pd.read_parquet(path)
            encoding = "utf-8"

        self.logger.info(
            f"Loaded {len(df):,} rows × {len(df.columns)} columns "
            f"from {path.name} (encoding={encoding})"
        )
        self.logger.info(f"Columns: {list(df.columns)}")

        return {
            "raw_data": df,
            "encoding": encoding,
        }
