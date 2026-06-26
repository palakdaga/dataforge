"""
Cleaning Agent — applies data cleaning strategies based on schema type.

Three strategies, all driven by schema_info (no hardcoded column names):

    Standard  — missing ≤ threshold: median/mode imputation, IQR clip
    Advanced  — missing > threshold: LLM-guided, Winsorize, drop cols
    Alternative — self-healing retry: switches strategies, relaxes thresholds
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats.mstats import winsorize as sp_winsorize

from src.agents.base import BaseAgent
from src.config import Config
from src.llm.engine import LLMEngine
from src.state import PipelineState

logger = logging.getLogger(__name__)


class CleaningAgent(BaseAgent):
    """Applies configurable cleaning strategies to the dataset."""

    def __init__(self) -> None:
        super().__init__()
        self._llm = LLMEngine()

    @property
    def name(self) -> str:
        return "Cleaning Agent"

    def execute(self, state: PipelineState) -> dict[str, Any]:
        df: pd.DataFrame = state["raw_data"].copy()
        schema: dict[str, Any] = state.get("schema_info") or {}
        quality: dict[str, Any] = state.get("quality_report") or {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing": {},
            "overall_missing_ratio": 0.0,
            "duplicates": 0,
            "outliers": {},
            "invalid": {},
        }
        strategy = state.get("cleaning_strategy", "standard")
        retry = state.get("retry_count", 0)
        log: list[str] = list(state.get("cleaning_log") or [])

        self.logger.info(f"Strategy: {strategy} (retry #{retry})")

        if strategy == "advanced":
            df, actions = self._clean_advanced(df, schema, quality)
        elif strategy == "alternative":
            df, actions = self._clean_alternative(df, schema, quality)
        else:
            df, actions = self._clean_standard(df, schema, quality)

        log.extend(actions)
        self.logger.info(f"Applied {len(actions)} cleaning actions")

        return {
            "cleaned_data": df,
            "cleaning_log": log,
        }

    # ── Standard Cleaning ──────────────────────────────────────────────

    def _clean_standard(
        self,
        df: pd.DataFrame,
        schema: dict[str, Any],
        quality: dict[str, Any],
    ) -> tuple[pd.DataFrame, list[str]]:
        """Conservative cleaning: median/mode, IQR clip, dedup."""
        actions: list[str] = []

        # 1. Remove duplicates
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        if removed > 0:
            actions.append(f"Removed {removed:,} duplicate rows")

        # 2. Impute missing values by type
        for col, info in schema.items():
            if col not in df.columns:
                continue
            missing = df[col].isna().sum()
            if missing == 0:
                continue

            detected = info["detected_type"]

            if detected in ("numerical", "geo"):
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                actions.append(
                    f"Filled {missing} missing in '{col}' with median ({median_val:.4g})"
                )

            elif detected == "categorical":
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    df[col] = df[col].fillna(mode_val.iloc[0])
                    actions.append(
                        f"Filled {missing} missing in '{col}' with mode ('{mode_val.iloc[0]}')"
                    )

            elif detected == "datetime":
                before_len = len(df)
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                df = df.dropna(subset=[col])
                dropped = before_len - len(df)
                if dropped > 0:
                    actions.append(
                        f"Dropped {dropped} rows with unparseable datetime in '{col}'"
                    )

        # 3. Clip outliers (numerical only)
        for col, outlier_info in quality.get("outliers", {}).items():
            if col not in df.columns:
                continue
            if outlier_info.get("count", 0) == 0:
                continue
            lower = outlier_info["lower"]
            upper = outlier_info["upper"]
            clipped = int(((df[col] < lower) | (df[col] > upper)).sum())
            df[col] = df[col].clip(lower=lower, upper=upper)
            if clipped > 0:
                actions.append(
                    f"Clipped {clipped} outliers in '{col}' to [{lower:.4g}, {upper:.4g}]"
                )

        # 4. Standardise datetimes
        for col, info in schema.items():
            if col not in df.columns:
                continue
            if info["detected_type"] == "datetime":
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                    actions.append(f"Standardised datetime format in '{col}'")

        # 5. Filter invalid geo values
        for col, info in schema.items():
            if col not in df.columns:
                continue
            if info["detected_type"] == "geo":
                before_len = len(df)
                df = df[df[col].between(-180, 180) | df[col].isna()]
                filtered = before_len - len(df)
                if filtered > 0:
                    actions.append(
                        f"Filtered {filtered} invalid geo values in '{col}'"
                    )

        return df, actions

    # ── Advanced Cleaning (LLM-guided) ─────────────────────────────────

    def _clean_advanced(
        self,
        df: pd.DataFrame,
        schema: dict[str, Any],
        quality: dict[str, Any],
    ) -> tuple[pd.DataFrame, list[str]]:
        """LLM-guided cleaning for datasets with high missing ratios."""
        actions: list[str] = []

        # 1. Drop columns with >50 % missing
        for col, info in quality.get("missing", {}).items():
            if col not in df.columns:
                continue
            if info["ratio"] > Config.high_missing_column_drop:
                df = df.drop(columns=[col])
                actions.append(
                    f"Dropped column '{col}' ({info['ratio']:.0%} missing)"
                )

        # 2. Remove duplicates (subset-based: ignore identifiers)
        non_id_cols = [
            c for c, s in schema.items()
            if s["detected_type"] != "identifier" and c in df.columns
        ]
        if non_id_cols:
            before = len(df)
            df = df.drop_duplicates(subset=non_id_cols)
            removed = before - len(df)
            if removed > 0:
                actions.append(
                    f"Removed {removed:,} duplicate rows (subset-based)"
                )

        # 3. LLM-decided imputation per remaining column
        for col in list(df.columns):
            missing = df[col].isna().sum()
            if missing == 0:
                continue
            col_schema = schema.get(col, {})

            # Build stats for LLM
            stats: dict[str, Any] = {
                "dtype": col_schema.get("dtype", str(df[col].dtype)),
                "detected_type": col_schema.get("detected_type", "unknown"),
                "missing_ratio": missing / len(df) if len(df) > 0 else 0.0,
                "total_rows": len(df),
                "unique_count": int(df[col].nunique()),
            }

            if pd.api.types.is_numeric_dtype(df[col]):
                series = df[col].dropna()
                stats["mean"] = f"{series.mean():.4g}" if len(series) > 0 else "N/A"
                stats["median"] = f"{series.median():.4g}" if len(series) > 0 else "N/A"
                stats["std"] = f"{series.std():.4g}" if len(series) > 0 else "N/A"
                stats["skewness"] = f"{series.skew():.4g}" if len(series) > 0 else "N/A"
            else:
                stats.update({"mean": "N/A", "median": "N/A", "std": "N/A", "skewness": "N/A"})

            strategy = self._llm.decide_imputation(col, stats)
            df, action = self._apply_imputation(df, col, strategy)
            if action:
                actions.append(action)

        # 4. Winsorize outliers
        for col, outlier_info in quality.get("outliers", {}).items():
            if col not in df.columns:
                continue
            if outlier_info.get("count", 0) == 0:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                # Winsorize at 5th and 95th percentiles
                non_null_mask = df[col].notna()
                if non_null_mask.sum() > 0:
                    df.loc[non_null_mask, col] = sp_winsorize(
                        df.loc[non_null_mask, col], limits=[0.05, 0.05]
                    )
                    actions.append(f"Winsorised outliers in '{col}' (5th–95th pctile)")

        return df, actions

    # ── Alternative Cleaning (self-healing) ────────────────────────────

    def _clean_alternative(
        self,
        df: pd.DataFrame,
        schema: dict[str, Any],
        quality: dict[str, Any],
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Retry strategy: switches imputation (median↔mean) and
        outlier handling (clip↔drop). Relaxes thresholds.
        """
        actions: list[str] = ["[Alternative strategy — self-healing retry]"]

        # 1. Remove duplicates
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        if removed > 0:
            actions.append(f"Removed {removed:,} duplicate rows")

        # 2. Impute with MEAN (instead of median)
        for col, info in schema.items():
            if col not in df.columns:
                continue
            missing = df[col].isna().sum()
            if missing == 0:
                continue

            detected = info["detected_type"]
            if detected in ("numerical", "geo"):
                mean_val = df[col].mean()
                df[col] = df[col].fillna(mean_val)
                actions.append(
                    f"Filled {missing} missing in '{col}' with mean ({mean_val:.4g})"
                )
            elif detected == "categorical":
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    df[col] = df[col].fillna(mode_val.iloc[0])
                    actions.append(
                        f"Filled {missing} missing in '{col}' with mode"
                    )
            elif detected == "datetime":
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                df = df.dropna(subset=[col])
                actions.append(f"Dropped rows with invalid datetime in '{col}'")

        # 3. DROP outliers (instead of clipping)
        for col, outlier_info in quality.get("outliers", {}).items():
            if col not in df.columns:
                continue
            if outlier_info.get("count", 0) == 0:
                continue
            lower = outlier_info["lower"]
            upper = outlier_info["upper"]
            # Use wider bounds (2× IQR instead of 1.5×)
            q1 = outlier_info.get("q1", lower)
            q3 = outlier_info.get("q3", upper)
            iqr = q3 - q1
            wide_lower = q1 - 2.0 * iqr
            wide_upper = q3 + 2.0 * iqr
            before_len = len(df)
            df = df[(df[col] >= wide_lower) & (df[col] <= wide_upper)]
            dropped = before_len - len(df)
            if dropped > 0:
                actions.append(
                    f"Dropped {dropped} outlier rows in '{col}' (2×IQR)"
                )

        return df, actions

    # ── Imputation Helpers ─────────────────────────────────────────────

    @staticmethod
    def _apply_imputation(
        df: pd.DataFrame, col: str, strategy: str
    ) -> tuple[pd.DataFrame, str | None]:
        """Apply a named imputation strategy to a column."""
        missing = df[col].isna().sum()
        if missing == 0:
            return df, None

        if strategy == "mean" and pd.api.types.is_numeric_dtype(df[col]):
            val = df[col].mean()
            df[col] = df[col].fillna(val)
            return df, f"Imputed '{col}' with mean ({val:.4g})"

        elif strategy == "median" and pd.api.types.is_numeric_dtype(df[col]):
            val = df[col].median()
            df[col] = df[col].fillna(val)
            return df, f"Imputed '{col}' with median ({val:.4g})"

        elif strategy == "mode":
            mode = df[col].mode()
            if len(mode) > 0:
                df[col] = df[col].fillna(mode.iloc[0])
                return df, f"Imputed '{col}' with mode ('{mode.iloc[0]}')"
            return df, None

        elif strategy == "ffill":
            df[col] = df[col].ffill().bfill()
            return df, f"Imputed '{col}' with forward/backward fill"

        elif strategy == "drop_rows":
            before = len(df)
            df = df.dropna(subset=[col])
            dropped = before - len(df)
            return df, f"Dropped {dropped} rows with missing '{col}'"

        elif strategy == "drop_column":
            df = df.drop(columns=[col])
            return df, f"Dropped column '{col}' entirely"

        else:
            # Unknown strategy — fallback to median for numeric, mode for rest
            if pd.api.types.is_numeric_dtype(df[col]):
                val = df[col].median()
                df[col] = df[col].fillna(val)
                return df, f"Imputed '{col}' with median (fallback) ({val:.4g})"
            mode = df[col].mode()
            if len(mode) > 0:
                df[col] = df[col].fillna(mode.iloc[0])
                return df, f"Imputed '{col}' with mode (fallback)"
            return df, None
