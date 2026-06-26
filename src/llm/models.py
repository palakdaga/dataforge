"""
Pydantic models for structured LLM outputs.

Used with LangChain's ``with_structured_output()`` to guarantee
well-typed responses from the LLM, eliminating manual JSON parsing.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ── Strategy Decision ──────────────────────────────────────────────────

class StrategyDecision(BaseModel):
    """LLM decision on which cleaning strategy to use."""
    strategy: Literal["standard", "advanced"] = Field(
        description="The cleaning strategy to apply."
    )
    reasoning: str = Field(
        description="One-sentence explanation of why this strategy was chosen."
    )


# ── Self-Healing Fixes ─────────────────────────────────────────────────

class HealingFix(BaseModel):
    """A single targeted fix for a validation failure."""
    column: str = Field(description="Column name to fix, or '_all_' for global actions.")
    action: Literal[
        "mean", "median", "mode", "drop_rows", "drop_column",
        "widen_bounds", "skip",
    ] = Field(description="The remediation action to apply.")
    reason: str = Field(description="Why this fix is appropriate.")


class HealingResponse(BaseModel):
    """LLM-recommended fixes after validation failure."""
    fixes: list[HealingFix] = Field(
        default_factory=list,
        description="List of targeted column-level fixes.",
    )
    overall_approach: str = Field(
        description="One-sentence summary of the healing strategy."
    )


# ── Cross-Column Anomalies ─────────────────────────────────────────────

class CrossColumnAnomaly(BaseModel):
    """A single cross-column logical inconsistency."""
    columns: list[str] = Field(description="Columns involved in the anomaly.")
    description: str = Field(description="What is logically wrong.")
    severity: Literal["high", "medium", "low"] = Field(
        description="Impact severity."
    )
    suggested_action: Literal["filter", "flag", "investigate"] = Field(
        description="Recommended remediation."
    )


class CrossColumnResponse(BaseModel):
    """LLM analysis of cross-column anomalies."""
    anomalies: list[CrossColumnAnomaly] = Field(
        default_factory=list,
        description="Detected cross-column anomalies.",
    )
    summary: str = Field(
        description="One-sentence overview of findings."
    )
