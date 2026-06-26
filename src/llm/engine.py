"""
LLM Decision Engine — abstraction over LLM provider with rule-based
fallback.

Key design:
    • Agents call ``engine.decide_imputation()`` — they don't know
      whether it's an LLM or rule-based heuristic answering.
    • If ``GROQ_API_KEY`` is missing or the LLM fails, the engine
      silently falls back to deterministic rules.
    • Swapping to a different LLM provider = change this file only.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

from src.config import Config
from src.llm.models import (
    CrossColumnResponse,
    HealingResponse,
    StrategyDecision,
)
from src.llm.prompts import (
    ANOMALY_PROMPT,
    CROSS_COLUMN_ANOMALY_PROMPT,
    IMPUTATION_PROMPT,
    INSIGHT_PROMPT,
    SELF_HEALING_PROMPT,
    STRATEGY_DECISION_PROMPT,
)

logger = logging.getLogger(__name__)


class LLMEngine:
    """
    Provides LLM-powered decision making with automatic fallback.

    Usage::

        engine = LLMEngine()
        strategy = engine.decide_imputation("age", stats)
        summary  = engine.generate_insights(before, after)
    """

    def __init__(self) -> None:
        self.llm = None
        self.fallback_mode = True

        api_key = os.getenv("GROQ_API_KEY", "")
        if api_key and api_key != "your_groq_api_key_here":
            try:
                from langchain_groq import ChatGroq

                self.llm = ChatGroq(
                    model=Config.groq_model,
                    temperature=Config.llm_temperature,
                    max_retries=Config.llm_max_retries,
                    api_key=api_key,
                )
                self.fallback_mode = False
                logger.info("LLM Engine initialised (Groq: %s)", Config.groq_model)
            except Exception as exc:
                logger.warning("LLM init failed, using fallback: %s", exc)
        else:
            logger.info("No GROQ_API_KEY — using rule-based fallback mode")

    # ── Public API ─────────────────────────────────────────────────────

    def decide_imputation(
        self,
        column_name: str,
        stats: dict[str, Any],
    ) -> str:
        """
        Decide imputation strategy for a single column.

        Returns one of: mean, median, mode, ffill, drop_rows, drop_column.
        """
        if self.fallback_mode:
            return self._rule_based_imputation(stats)

        try:
            chain = IMPUTATION_PROMPT | self.llm
            result = chain.invoke({
                "column_name": column_name,
                "dtype": stats.get("dtype", "unknown"),
                "detected_type": stats.get("detected_type", "unknown"),
                "missing_ratio": stats.get("missing_ratio", 0.0),
                "mean": stats.get("mean", "N/A"),
                "median": stats.get("median", "N/A"),
                "std": stats.get("std", "N/A"),
                "skewness": stats.get("skewness", "N/A"),
                "unique_count": stats.get("unique_count", 0),
                "total_rows": stats.get("total_rows", 0),
            })
            strategy = result.content.strip().lower()
            valid = {"mean", "median", "mode", "ffill", "drop_rows", "drop_column"}
            if strategy in valid:
                logger.info(f"LLM decided: {column_name} → {strategy}")
                return strategy
            logger.warning(
                f"LLM returned invalid strategy '{strategy}', falling back"
            )
            return self._rule_based_imputation(stats)
        except Exception as exc:
            logger.warning(f"LLM call failed for {column_name}: {exc}")
            return self._rule_based_imputation(stats)

    def analyze_anomalies(self, quality_report: dict[str, Any]) -> str:
        """Generate contextual anomaly analysis from quality metrics."""
        if self.fallback_mode:
            return self._rule_based_anomaly_summary(quality_report)

        try:
            # Format details for the prompt
            missing_details = "\n".join(
                f"  - {col}: {info['count']} missing ({info['ratio']:.1%})"
                for col, info in quality_report.get("missing", {}).items()
                if info.get("count", 0) > 0
            ) or "  None"

            outlier_details = "\n".join(
                f"  - {col}: {info['count']} outliers"
                for col, info in quality_report.get("outliers", {}).items()
                if info.get("count", 0) > 0
            ) or "  None"

            invalid_details = "\n".join(
                f"  - {col}: {', '.join(issues)}"
                for col, issues in quality_report.get("invalid", {}).items()
                if issues
            ) or "  None"

            chain = ANOMALY_PROMPT | self.llm
            result = chain.invoke({
                "total_rows": quality_report.get("total_rows", 0),
                "total_columns": quality_report.get("total_columns", 0),
                "overall_missing_ratio": quality_report.get(
                    "overall_missing_ratio", 0.0
                ),
                "duplicates": quality_report.get("duplicates", 0),
                "missing_details": missing_details,
                "outlier_details": outlier_details,
                "invalid_details": invalid_details,
            })
            return result.content.strip()
        except Exception as exc:
            logger.warning(f"LLM anomaly analysis failed: {exc}")
            return self._rule_based_anomaly_summary(quality_report)

    def generate_insights(
        self,
        before_metrics: dict[str, Any],
        after_metrics: dict[str, Any],
        actions: list[str],
        strategy: str,
        validation_passed: bool,
        retry_count: int,
    ) -> str:
        """Generate a natural language cleaning summary."""
        if self.fallback_mode:
            return self._rule_based_summary(
                before_metrics, after_metrics, actions, strategy, validation_passed
            )

        try:
            chain = INSIGHT_PROMPT | self.llm
            result = chain.invoke({
                "before_rows": before_metrics.get("rows", 0),
                "before_columns": before_metrics.get("columns", 0),
                "before_missing": before_metrics.get("missing_ratio", 0.0),
                "before_duplicates": before_metrics.get("duplicates", 0),
                "before_outlier_cols": before_metrics.get("outlier_columns", 0),
                "after_rows": after_metrics.get("rows", 0),
                "after_columns": after_metrics.get("columns", 0),
                "after_missing": after_metrics.get("missing_ratio", 0.0),
                "after_duplicates": after_metrics.get("duplicates", 0),
                "actions": "\n".join(f"  - {a}" for a in actions),
                "strategy": strategy,
                "validation_passed": str(validation_passed),
                "retry_count": retry_count,
            })
            return result.content.strip()
        except Exception as exc:
            logger.warning(f"LLM insight generation failed: {exc}")
            return self._rule_based_summary(
                before_metrics, after_metrics, actions, strategy, validation_passed
            )

    # ── Upgrade 1: LLM-driven strategy routing ────────────────────────

    def decide_cleaning_strategy(
        self,
        quality_report: dict[str, Any],
    ) -> dict[str, str]:
        """
        LLM decides the cleaning strategy based on the full quality report.

        Returns {"strategy": "standard"|"advanced", "reasoning": "..."}.
        Replaces the old threshold-based `if missing > 0.15` check.
        """
        if self.fallback_mode:
            return self._rule_based_strategy(quality_report)

        try:
            missing = quality_report.get("missing", {})
            outliers = quality_report.get("outliers", {})

            column_missing = "\n".join(
                f"  - {col}: {info['ratio']:.1%} missing"
                for col, info in missing.items()
                if info.get("ratio", 0) > 0.01
            ) or "  All columns < 1% missing"

            outlier_summary = "\n".join(
                f"  - {col}: {info['count']} outliers (bounds: [{info.get('lower', '?')}, {info.get('upper', '?')}])"
                for col, info in outliers.items()
                if info.get("count", 0) > 0
            ) or "  No significant outliers"

            high_missing = [
                col for col, info in missing.items()
                if info.get("ratio", 0) > 0.20
            ]

            structured_llm = self.llm.with_structured_output(StrategyDecision)
            chain = STRATEGY_DECISION_PROMPT | structured_llm
            decision: StrategyDecision = chain.invoke({
                "total_rows": quality_report.get("total_rows", 0),
                "total_columns": quality_report.get("total_columns", 0),
                "overall_missing_ratio": quality_report.get("overall_missing_ratio", 0.0),
                "duplicates": quality_report.get("duplicates", 0),
                "duplicate_ratio": quality_report.get("duplicate_ratio", 0.0),
                "outlier_column_count": sum(
                    1 for v in outliers.values() if v.get("count", 0) > 0
                ),
                "high_missing_columns": ", ".join(high_missing) or "None",
                "invalid_column_count": len(quality_report.get("invalid", {})),
                "column_missing_details": column_missing,
                "outlier_summary": outlier_summary,
            })

            logger.info(
                f"LLM strategy decision: {decision.strategy} — {decision.reasoning}"
            )
            return {"strategy": decision.strategy, "reasoning": decision.reasoning}

        except Exception as exc:
            logger.warning(f"LLM strategy decision failed: {exc}")
            return self._rule_based_strategy(quality_report)

    # ── Upgrade 2: Intelligent self-healing ────────────────────────────

    def decide_healing_fixes(
        self,
        validation_errors: list[str],
        previous_actions: list[str],
        previous_strategy: str,
        current_data_stats: dict[str, Any],
    ) -> dict[str, Any]:
        """
        LLM analyzes why validation failed and recommends targeted fixes.

        Returns {"fixes": [{"column": ..., "action": ..., "reason": ...}],
                 "overall_approach": "..."}.
        """
        if self.fallback_mode:
            return self._rule_based_healing(validation_errors, previous_strategy)

        try:
            remaining_missing = "\n".join(
                f"  - {col}: {info['ratio']:.1%}"
                for col, info in current_data_stats.get("missing", {}).items()
                if info.get("ratio", 0) > 0
            ) or "  None"

            remaining_outliers = "\n".join(
                f"  - {col}: {info['count']} outliers"
                for col, info in current_data_stats.get("outliers", {}).items()
                if info.get("count", 0) > 0
            ) or "  None"

            structured_llm = self.llm.with_structured_output(HealingResponse)
            chain = SELF_HEALING_PROMPT | structured_llm
            healing: HealingResponse = chain.invoke({
                "validation_errors": "\n".join(f"  - {e}" for e in validation_errors),
                "previous_actions": "\n".join(f"  - {a}" for a in previous_actions[-10:]),
                "previous_strategy": previous_strategy,
                "current_rows": current_data_stats.get("total_rows", 0),
                "remaining_missing": remaining_missing,
                "remaining_outliers": remaining_outliers,
            })

            result = healing.model_dump()
            logger.info(
                f"LLM healing: {healing.overall_approach}"
            )
            return result

        except Exception as exc:
            logger.warning(f"LLM healing decision failed: {exc}")
            return self._rule_based_healing(validation_errors, previous_strategy)

    # ── Upgrade 3: Cross-column anomaly detection ─────────────────────

    def detect_cross_column_anomalies(
        self,
        df: Any,  # pd.DataFrame
        schema_info: dict[str, Any],
    ) -> dict[str, Any]:
        """
        LLM detects logical inconsistencies between columns that
        statistical methods (IQR, z-score) cannot catch.

        Returns {"anomalies": [...], "summary": "..."}.
        """
        import pandas as pd

        if self.fallback_mode:
            return self._rule_based_cross_column(df, schema_info)

        try:
            # Build schema summary
            schema_summary = "\n".join(
                f"  - {col}: {info.get('detected_type', 'unknown')} "
                f"(dtype={info.get('dtype', '?')})"
                for col, info in schema_info.items()
            )

            # Build column statistics
            stats_lines = []
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    s = df[col].dropna()
                    if len(s) > 0:
                        stats_lines.append(
                            f"  - {col}: min={s.min():.4g}, max={s.max():.4g}, "
                            f"mean={s.mean():.4g}, median={s.median():.4g}, "
                            f"zeros={int((s == 0).sum())}, negatives={int((s < 0).sum())}"
                        )
            column_stats = "\n".join(stats_lines) or "  No numerical columns"

            # Sample rows as text
            sample = df.head(10).to_string(index=False, max_cols=15)

            # Correlations between numerical columns
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(num_cols) >= 2:
                corr = df[num_cols[:10]].corr().round(2).to_string()
            else:
                corr = "  Not enough numerical columns for correlation"

            structured_llm = self.llm.with_structured_output(CrossColumnResponse)
            chain = CROSS_COLUMN_ANOMALY_PROMPT | structured_llm
            response: CrossColumnResponse = chain.invoke({
                "schema_summary": schema_summary,
                "column_stats": column_stats,
                "sample_rows": sample,
                "correlations": corr,
            })

            result = response.model_dump()
            n = len(response.anomalies)
            logger.info(
                f"LLM cross-column analysis: {n} anomalies found — "
                f"{response.summary}"
            )
            return result

        except Exception as exc:
            logger.warning(f"LLM cross-column detection failed: {exc}")
            return self._rule_based_cross_column(df, schema_info)

    # ── Rule-Based Fallbacks ───────────────────────────────────────────

    @staticmethod
    def _rule_based_imputation(stats: dict[str, Any]) -> str:
        """Deterministic imputation strategy when LLM is unavailable."""
        dtype = stats.get("detected_type", "")
        missing_ratio = stats.get("missing_ratio", 0.0)

        # Too much missing → drop the column
        if missing_ratio > 0.5:
            return "drop_column"

        # Categorical / identifier → mode
        if dtype in ("categorical", "identifier"):
            return "mode"

        # Datetime → drop rows (can't impute time meaningfully)
        if dtype == "datetime":
            return "drop_rows"

        # Numerical — use skewness to decide
        skewness = stats.get("skewness", 0)
        try:
            if abs(float(skewness)) > 1.0:
                return "median"  # skewed → median is more robust
        except (TypeError, ValueError):
            pass
        return "median"  # default safe choice

    @staticmethod
    def _rule_based_anomaly_summary(qr: dict[str, Any]) -> str:
        parts = []
        total = qr.get("total_rows", 0)
        missing = qr.get("overall_missing_ratio", 0.0)
        dupes = qr.get("duplicates", 0)
        n_outlier_cols = len(
            [c for c, v in qr.get("outliers", {}).items() if v.get("count", 0) > 0]
        )

        if missing > 0:
            parts.append(f"The dataset has {missing:.1%} missing values overall.")
        if dupes > 0:
            parts.append(
                f"Found {dupes:,} duplicate rows ({dupes / max(total, 1):.1%})."
            )
        if n_outlier_cols > 0:
            parts.append(f"Outliers detected in {n_outlier_cols} column(s).")

        return " ".join(parts) or "No significant data quality issues detected."

    @staticmethod
    def _rule_based_summary(
        before: dict[str, Any],
        after: dict[str, Any],
        actions: list[str],
        strategy: str,
        validation_passed: bool,
    ) -> str:
        row_diff = before.get("rows", 0) - after.get("rows", 0)
        lines = [
            f"Cleaning pipeline completed using {strategy} strategy.",
            f"Processed {before.get('rows', 0):,} rows "
            f"({before.get('columns', 0)} columns).",
        ]
        if row_diff > 0:
            lines.append(f"Removed {row_diff:,} rows during cleaning.")
        if before.get("duplicates", 0) > 0:
            lines.append(
                f"Eliminated {before['duplicates']:,} duplicate rows."
            )
        miss_before = before.get("missing_ratio", 0)
        miss_after = after.get("missing_ratio", 0)
        if miss_before > 0:
            lines.append(
                f"Reduced missing values from {miss_before:.1%} to {miss_after:.1%}."
            )
        lines.append(
            f"Validation {'passed ✓' if validation_passed else 'failed ✗'}."
        )
        return " ".join(lines)

    @staticmethod
    def _rule_based_strategy(qr: dict[str, Any]) -> dict[str, str]:
        """Rule-based cleaning strategy decision."""
        missing = qr.get("overall_missing_ratio", 0.0)
        dupes = qr.get("duplicate_ratio", 0.0)
        outlier_cols = sum(
            1 for v in qr.get("outliers", {}).values()
            if v.get("count", 0) > 0
        )
        total_cols = qr.get("total_columns", 1)
        high_missing_cols = sum(
            1 for v in qr.get("missing", {}).values()
            if v.get("ratio", 0) > 0.20
        )

        # Multi-signal scoring instead of single threshold
        severity_score = 0
        if missing > 0.10:
            severity_score += 2
        if missing > 0.05:
            severity_score += 1
        if high_missing_cols > 0:
            severity_score += 2
        if outlier_cols / max(total_cols, 1) > 0.3:
            severity_score += 1
        if dupes > 0.05:
            severity_score += 1

        if severity_score >= 3:
            return {
                "strategy": "advanced",
                "reasoning": (
                    f"Severity score {severity_score}/7: "
                    f"{missing:.0%} missing, {high_missing_cols} high-missing columns, "
                    f"{outlier_cols} outlier columns"
                ),
            }
        return {
            "strategy": "standard",
            "reasoning": (
                f"Severity score {severity_score}/7: "
                f"data quality issues are manageable with standard cleaning"
            ),
        }

    @staticmethod
    def _rule_based_healing(
        validation_errors: list[str],
        previous_strategy: str,
    ) -> dict[str, Any]:
        """Rule-based self-healing fix recommendations."""
        fixes = []
        for err in validation_errors:
            err_lower = err.lower()
            if "missing" in err_lower:
                # Extract column name from error message
                col = err.split("'")[1] if "'" in err else "unknown"
                # Switch strategy: if we used median before, try drop_rows
                if previous_strategy in ("standard", "alternative"):
                    fixes.append({
                        "column": col,
                        "action": "drop_rows",
                        "reason": "Previous imputation insufficient, dropping rows with missing values",
                    })
                else:
                    fixes.append({
                        "column": col,
                        "action": "median",
                        "reason": "Trying median imputation as fallback",
                    })
            elif "duplicate" in err_lower:
                fixes.append({
                    "column": "_all_",
                    "action": "drop_rows",
                    "reason": "Additional deduplication needed",
                })
            elif "lost" in err_lower or "rows" in err_lower:
                fixes.append({
                    "column": "_all_",
                    "action": "widen_bounds",
                    "reason": "Previous cleaning was too aggressive, relaxing thresholds",
                })

        return {
            "fixes": fixes,
            "overall_approach": (
                f"Targeted fixes for {len(validation_errors)} validation errors "
                f"(switched from {previous_strategy})"
            ),
        }

    @staticmethod
    def _rule_based_cross_column(df: Any, schema_info: dict[str, Any]) -> dict[str, Any]:
        """Rule-based cross-column anomaly detection."""
        import pandas as pd
        anomalies = []

        num_cols = [
            c for c, s in schema_info.items()
            if s.get("detected_type") == "numerical" and c in df.columns
        ]

        # Check for negative values in columns that should be positive
        for col in num_cols:
            s = df[col].dropna()
            if len(s) > 0 and s.median() >= 0:
                neg_count = int((s < 0).sum())
                if neg_count > 0:
                    anomalies.append({
                        "columns": [col],
                        "description": f"{neg_count} negative values in a typically non-negative column",
                        "severity": "medium",
                        "suggested_action": "investigate",
                    })

        # Check for datetime columns where end < start
        dt_cols = [
            c for c, s in schema_info.items()
            if s.get("detected_type") == "datetime" and c in df.columns
        ]
        if len(dt_cols) >= 2:
            for i, c1 in enumerate(dt_cols):
                for c2 in dt_cols[i + 1:]:
                    try:
                        s1 = pd.to_datetime(df[c1], errors="coerce")
                        s2 = pd.to_datetime(df[c2], errors="coerce")
                        backwards = int((s2 < s1).sum())
                        if backwards > 0 and "start" in c1.lower() and "end" in c2.lower():
                            anomalies.append({
                                "columns": [c1, c2],
                                "description": f"{backwards} rows where {c2} < {c1} (temporal impossibility)",
                                "severity": "high",
                                "suggested_action": "filter",
                            })
                    except Exception:
                        pass

        # Check for zero values in columns correlated with non-zero peers
        if len(num_cols) >= 2:
            for i, c1 in enumerate(num_cols[:5]):
                for c2 in num_cols[i + 1:5]:
                    try:
                        mask = (df[c1] == 0) & (df[c2] > df[c2].quantile(0.75))
                        suspicious = int(mask.sum())
                        if suspicious > 10:
                            anomalies.append({
                                "columns": [c1, c2],
                                "description": (
                                    f"{suspicious} rows where '{c1}'=0 but "
                                    f"'{c2}' is above 75th percentile (possibly contradictory)"
                                ),
                                "severity": "medium",
                                "suggested_action": "investigate",
                            })
                    except Exception:
                        pass

        return {
            "anomalies": anomalies,
            "summary": (
                f"Found {len(anomalies)} potential cross-column anomalies"
                if anomalies else "No cross-column anomalies detected"
            ),
        }
