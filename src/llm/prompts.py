"""
Modular prompt templates for the LLM decision engine.

Each prompt is a ``ChatPromptTemplate`` that accepts structured
variables and produces a well-defined instruction to the LLM.
All prompts are dataset-agnostic — they operate on column statistics,
not column names.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate


# ── Imputation Strategy Prompt ─────────────────────────────────────────

IMPUTATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a senior data engineer. Given column statistics, "
        "decide the best imputation strategy. Respond with ONLY one of: "
        "mean, median, mode, ffill, drop_rows, drop_column. "
        "No explanation, just the single word.",
    ),
    (
        "human",
        "Column: {column_name}\n"
        "Data type: {dtype}\n"
        "Detected semantic type: {detected_type}\n"
        "Missing ratio: {missing_ratio:.2%}\n"
        "Mean: {mean}\n"
        "Median: {median}\n"
        "Std dev: {std}\n"
        "Skewness: {skewness}\n"
        "Unique values: {unique_count}\n"
        "Total rows: {total_rows}\n\n"
        "What imputation strategy should be used?",
    ),
])


# ── Anomaly Analysis Prompt ────────────────────────────────────────────

ANOMALY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a data quality analyst. Analyze the data quality issues "
        "and provide a concise contextual analysis. Focus on patterns, "
        "likely root causes, and how the issues relate to each other. "
        "Keep your response under 200 words.",
    ),
    (
        "human",
        "Dataset Quality Summary:\n"
        "Total rows: {total_rows}\n"
        "Total columns: {total_columns}\n"
        "Overall missing ratio: {overall_missing_ratio:.2%}\n"
        "Duplicate rows: {duplicates}\n\n"
        "Columns with missing values:\n{missing_details}\n\n"
        "Columns with outliers:\n{outlier_details}\n\n"
        "Invalid format issues:\n{invalid_details}\n\n"
        "Provide a contextual analysis of these data quality issues.",
    ),
])


# ── Insight / Summary Prompt ──────────────────────────────────────────

INSIGHT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a data quality reporter. Generate a clear, professional "
        "natural language summary of the cleaning operations performed. "
        "Highlight the most impactful changes. Keep it under 300 words.",
    ),
    (
        "human",
        "=== Before Cleaning ===\n"
        "Rows: {before_rows}\n"
        "Columns: {before_columns}\n"
        "Missing ratio: {before_missing:.2%}\n"
        "Duplicates: {before_duplicates}\n"
        "Outlier columns: {before_outlier_cols}\n\n"
        "=== After Cleaning ===\n"
        "Rows: {after_rows}\n"
        "Columns: {after_columns}\n"
        "Missing ratio: {after_missing:.2%}\n"
        "Duplicates: {after_duplicates}\n\n"
        "=== Actions Taken ===\n{actions}\n\n"
        "Cleaning strategy used: {strategy}\n"
        "Validation passed: {validation_passed}\n"
        "Retries needed: {retry_count}\n\n"
        "Generate a professional summary of the cleaning pipeline results.",
    ),
])


# ── Strategy Decision Prompt (LLM-driven routing) ─────────────────────

STRATEGY_DECISION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a senior data engineer deciding the best cleaning strategy "
        "for a dataset. Analyze the quality report and choose ONE strategy.\n\n"
        "Options:\n"
        "  standard  — light cleaning: median/mode imputation, IQR clipping. "
        "Best when data is mostly clean with minor issues.\n"
        "  advanced  — aggressive cleaning: LLM-guided per-column imputation, "
        "column dropping, Winsorization. Best when data has serious quality "
        "problems across many columns.\n\n"
        "Respond with ONLY a JSON object (no markdown, no explanation):\n"
        '{{"strategy": "standard"|"advanced", "reasoning": "one sentence why"}}',
    ),
    (
        "human",
        "Dataset Quality Report:\n"
        "  Total rows: {total_rows}\n"
        "  Total columns: {total_columns}\n"
        "  Overall missing ratio: {overall_missing_ratio:.2%}\n"
        "  Duplicate rows: {duplicates} ({duplicate_ratio:.2%})\n"
        "  Columns with outliers: {outlier_column_count}\n"
        "  Columns with >20% missing: {high_missing_columns}\n"
        "  Columns with invalid formats: {invalid_column_count}\n\n"
        "Column-level missing:\n{column_missing_details}\n\n"
        "Outlier summary:\n{outlier_summary}\n\n"
        "What cleaning strategy should be used?",
    ),
])


# ── Self-Healing Prompt (intelligent retry) ────────────────────────────

SELF_HEALING_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a data pipeline debugger. The cleaning pipeline failed "
        "validation. Analyze the specific validation errors and the previous "
        "cleaning actions, then recommend targeted fixes.\n\n"
        "Respond with ONLY a JSON object (no markdown, no explanation):\n"
        '{{"fixes": ['
        '  {{"column": "col_name", "action": "mean|median|mode|drop_rows|drop_column|widen_bounds|skip", '
        '"reason": "why"}},'
        "  ..."
        "], "
        '"overall_approach": "one sentence describing the fix strategy"}}',
    ),
    (
        "human",
        "=== Validation Errors ===\n{validation_errors}\n\n"
        "=== Previous Cleaning Actions ===\n{previous_actions}\n\n"
        "=== Previous Strategy ===\n{previous_strategy}\n\n"
        "=== Current Data State ===\n"
        "Rows: {current_rows}\n"
        "Columns with remaining missing:\n{remaining_missing}\n"
        "Columns with remaining outliers:\n{remaining_outliers}\n\n"
        "What targeted fixes should be applied?",
    ),
])


# ── Cross-Column Anomaly Prompt ────────────────────────────────────────

CROSS_COLUMN_ANOMALY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a data quality expert specialising in cross-column anomaly "
        "detection. Given a sample of data with column statistics, identify "
        "logical inconsistencies that statistical methods (IQR, z-score) "
        "cannot catch.\n\n"
        "Examples of cross-column anomalies:\n"
        "  - distance=0 but fare>$50 (contradictory)\n"
        "  - end_time < start_time (temporal impossibility)\n"
        "  - quantity=-5 for a sales record (domain violation)\n"
        "  - age=3 but job_title='CEO' (logical impossibility)\n\n"
        "Respond with ONLY a JSON object (no markdown):\n"
        '{{"anomalies": ['
        '  {{"columns": ["col1", "col2"], "description": "what is wrong", '
        '"severity": "high|medium|low", '
        '"suggested_action": "filter|flag|investigate"}},'
        "  ..."
        "], "
        '"summary": "one sentence overview"}}',
    ),
    (
        "human",
        "=== Column Schema ===\n{schema_summary}\n\n"
        "=== Column Statistics ===\n{column_stats}\n\n"
        "=== Sample Rows (first 10) ===\n{sample_rows}\n\n"
        "=== Correlation Matrix (numerical columns) ===\n{correlations}\n\n"
        "Identify any cross-column anomalies or logical inconsistencies.",
    ),
])

