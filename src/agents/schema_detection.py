"""
Schema Detection Agent — automatically classifies column types.

Detected types:
    • numerical   — int/float columns
    • categorical — low-cardinality object/string columns
    • datetime    — columns that parse as dates
    • geo         — latitude/longitude columns (name heuristic + range)
    • identifier  — unique ID / primary key columns
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import BaseAgent
from src.config import Config
from src.state import PipelineState


# Regex patterns for geo column name detection
_GEO_PATTERNS = re.compile(
    r"(lat|lng|lon|longitude|latitude|geo|coord)", re.IGNORECASE
)
_ID_PATTERNS = re.compile(
    r"(_id$|^id$|^id_|_key$|^key_|_pk$|^index$)", re.IGNORECASE
)


class SchemaDetectionAgent(BaseAgent):
    """Analyses DataFrame columns and classifies their semantic types."""

    @property
    def name(self) -> str:
        return "Schema Detection Agent"

    def execute(self, state: PipelineState) -> dict[str, Any]:
        df: pd.DataFrame = state["raw_data"]
        schema: dict[str, Any] = {}

        for col in df.columns:
            series = df[col]
            info = self._classify_column(series, col, len(df))
            schema[col] = info
            self.logger.debug(
                f"  {col}: {info['detected_type']} "
                f"(dtype={info['dtype']}, null={info['null_count']})"
            )

        # Summary log
        type_counts: dict[str, int] = {}
        for v in schema.values():
            t = v["detected_type"]
            type_counts[t] = type_counts.get(t, 0) + 1
        self.logger.info(f"Schema summary: {type_counts}")

        return {"schema_info": schema}

    # ── Internal helpers ───────────────────────────────────────────────

    def _classify_column(
        self,
        series: pd.Series,
        col_name: str,
        total_rows: int,
    ) -> dict[str, Any]:
        """Classify a single column's semantic type."""
        base: dict[str, Any] = {
            "dtype": str(series.dtype),
            "null_count": int(series.isna().sum()),
            "unique_count": int(series.nunique()),
            "unique_ratio": series.nunique() / max(total_rows, 1),
            "sample_values": series.dropna().head(5).tolist(),
        }

        # ── Boolean → categorical ──────────────────────────────────────
        if pd.api.types.is_bool_dtype(series):
            base["detected_type"] = "categorical"
            return base

        # ── Try datetime first ─────────────────────────────────────────
        if self._is_datetime(series):
            base["detected_type"] = "datetime"
            return base

        # ── Geo (by name + value range) ────────────────────────────────
        if self._is_geo(series, col_name):
            base["detected_type"] = "geo"
            return base

        # ── Identifier / primary key ───────────────────────────────────
        if self._is_identifier(series, col_name, total_rows):
            base["detected_type"] = "identifier"
            return base

        # ── Numerical ──────────────────────────────────────────────────
        if pd.api.types.is_numeric_dtype(series):
            base["detected_type"] = "numerical"
            return base

        # ── Categorical (low cardinality) ──────────────────────────────
        if self._is_categorical(series, total_rows):
            base["detected_type"] = "categorical"
            return base

        # ── Default: categorical for object, numerical for numeric ─────
        if pd.api.types.is_numeric_dtype(series):
            base["detected_type"] = "numerical"
        else:
            base["detected_type"] = "categorical"
        return base

    @staticmethod
    def _is_datetime(series: pd.Series) -> bool:
        """Check if >80 % of non-null values parse as datetime."""
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        if pd.api.types.is_numeric_dtype(series):
            return False
        non_null = series.dropna()
        if len(non_null) == 0:
            return False
        try:
            parsed = pd.to_datetime(non_null, format="mixed", errors="coerce")
            success_ratio = parsed.notna().sum() / len(non_null)
            return success_ratio >= Config.datetime_parse_success_ratio
        except Exception:
            return False

    @staticmethod
    def _is_geo(series: pd.Series, col_name: str) -> bool:
        """Heuristic: name matches geo pattern AND values in [-180, 180]."""
        if not _GEO_PATTERNS.search(col_name):
            return False
        if not pd.api.types.is_numeric_dtype(series):
            return False
        non_null = series.dropna()
        if len(non_null) == 0:
            return False
        return (non_null.between(-180, 180).mean()) > 0.9

    @staticmethod
    def _is_identifier(
        series: pd.Series, col_name: str, total_rows: int
    ) -> bool:
        """Detect primary key / ID columns."""
        # Name heuristic — require the name to match an ID pattern
        if _ID_PATTERNS.search(col_name):
            return True
        # All unique + monotonic + large enough dataset (avoid false positives)
        if (
            total_rows >= 50
            and series.nunique() == total_rows
            and series.is_monotonic_increasing
        ):
            return True
        return False

    @staticmethod
    def _is_categorical(series: pd.Series, total_rows: int) -> bool:
        """Low cardinality → categorical."""
        unique_ratio = series.nunique() / max(total_rows, 1)
        return unique_ratio < Config.categorical_cardinality_ratio
