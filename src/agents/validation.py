"""
Validation Agent — ensures cleaned data meets quality thresholds.

All checks are generic:
    • Missing ratio below threshold
    • No duplicates
    • Not empty
    • Row retention above minimum
    • No infinite values in numerical columns
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import BaseAgent
from src.config import Config
from src.state import PipelineState


class ValidationAgent(BaseAgent):
    """Validates cleaned data against configurable quality gates."""

    @property
    def name(self) -> str:
        return "Validation Agent"

    def execute(self, state: PipelineState) -> dict[str, Any]:
        df = state.get("cleaned_data")
        raw_df: pd.DataFrame = state["raw_data"]
        schema: dict[str, Any] = state.get("schema_info", {})
        retry = state.get("retry_count", 0)

        errors: list[str] = []

        # ── Guard: no cleaned data from upstream ───────────────────────
        if df is None:
            errors.append("No cleaned data produced — upstream agent may have failed")
            self.logger.error("VALIDATION FAILED — no cleaned_data in state")
            return {
                "validation_passed": False,
                "validation_errors": errors,
                "retry_count": retry + 1,
            }

        # ── Check 1: Not empty ─────────────────────────────────────────
        if len(df) == 0:
            errors.append("Cleaned dataset is empty (0 rows)")
            # Short-circuit — everything else is meaningless
            self.logger.error("VALIDATION FAILED — dataset is empty")
            return {
                "validation_passed": False,
                "validation_errors": errors,
                "retry_count": retry + 1,
            }

        # ── Check 2: Missing values ────────────────────────────────────
        # Relax threshold on retries
        max_missing = Config.max_missing_ratio * (1 + retry * 0.5)
        for col in df.columns:
            ratio = df[col].isna().sum() / len(df)
            if ratio > max_missing:
                errors.append(
                    f"Column '{col}' has {ratio:.1%} missing "
                    f"(threshold {max_missing:.1%})"
                )

        # ── Check 3: Duplicates ────────────────────────────────────────
        max_dup = Config.max_duplicate_ratio
        dup_count = df.duplicated().sum()
        dup_ratio = dup_count / len(df)
        if dup_ratio > max_dup:
            errors.append(
                f"Found {dup_count:,} duplicates ({dup_ratio:.1%})"
            )

        # ── Check 4: Row retention ─────────────────────────────────────
        max_loss = Config.max_row_loss_ratio
        original_rows = len(raw_df)
        if original_rows > 0:
            loss = 1 - (len(df) / original_rows)
            if loss > max_loss:
                errors.append(
                    f"Lost {loss:.0%} of rows ({original_rows:,} → {len(df):,}), "
                    f"threshold is {max_loss:.0%}"
                )

        # ── Check 5: No infinite values ────────────────────────────────
        for col in df.select_dtypes(include=[np.number]).columns:
            inf_count = int(np.isinf(df[col]).sum())
            if inf_count > 0:
                errors.append(f"Column '{col}' has {inf_count} infinite values")

        # ── Check 6: No all-null columns ───────────────────────────────
        for col in df.columns:
            if df[col].isna().all():
                errors.append(f"Column '{col}' is entirely null")

        # ── Result ─────────────────────────────────────────────────────
        passed = len(errors) == 0

        if passed:
            self.logger.info("Validation PASSED ✓")
        else:
            self.logger.warning(
                f"Validation FAILED ✗ ({len(errors)} issues)"
            )
            for err in errors:
                self.logger.warning(f"  • {err}")

        return {
            "validation_passed": passed,
            "validation_errors": errors,
            "retry_count": retry + (0 if passed else 1),
        }
