"""
LangGraph workflow definition — wires all agents into a stateful,
self-healing pipeline with conditional routing.

Graph topology:
    ingest → detect_schema → assess_quality → [router] → clean →
    validate → [healer] → report → END
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, StateGraph

from src.agents.cleaning import CleaningAgent
from src.agents.data_quality import DataQualityAgent
from src.agents.ingestion import IngestionAgent
from src.agents.reporting import ReportingAgent
from src.agents.schema_detection import SchemaDetectionAgent
from src.agents.validation import ValidationAgent
from src.config import Config
from src.llm.engine import LLMEngine
from src.state import PipelineState

logger = logging.getLogger(__name__)

# ── Shared LLM engine for routing decisions ───────────────────────────
_llm_engine = LLMEngine()

# ── Instantiate agents once ────────────────────────────────────────────
_ingestion = IngestionAgent()
_schema = SchemaDetectionAgent()
_quality = DataQualityAgent()
_cleaning = CleaningAgent()
_validation = ValidationAgent()
_reporting = ReportingAgent()


# ── Node wrappers ──────────────────────────────────────────────────────
# LangGraph nodes are plain functions: state → state-update dict.
# We use the agent .run() method which includes error handling.


def ingest_node(state: PipelineState) -> dict[str, Any]:
    return _ingestion.run(state)


def schema_node(state: PipelineState) -> dict[str, Any]:
    return _schema.run(state)


def quality_node(state: PipelineState) -> dict[str, Any]:
    return _quality.run(state)


def clean_node(state: PipelineState) -> dict[str, Any]:
    return _cleaning.run(state)


def validate_node(state: PipelineState) -> dict[str, Any]:
    return _validation.run(state)


def report_node(state: PipelineState) -> dict[str, Any]:
    return _reporting.run(state)


# ── Routing functions ──────────────────────────────────────────────────

def quality_router(state: PipelineState) -> str:
    """
    LLM-driven route after quality assessment.

    The LLM analyses the full quality report (missing ratios, outlier
    counts, invalid formats) and decides whether standard or advanced
    cleaning is appropriate.  Falls back to multi-signal scoring if
    no LLM is available.

    Returns the name of the next node to execute.
    """
    qr = state.get("quality_report", {})

    # ── LLM decides the strategy ───────────────────────────────────
    decision = _llm_engine.decide_cleaning_strategy(qr)
    strategy = decision.get("strategy", "standard")
    reasoning = decision.get("reasoning", "")

    logger.info(
        f"[Router] LLM decision: {strategy.upper()} — {reasoning}"
    )

    if strategy == "advanced":
        return "set_advanced"
    return "set_standard"


def set_standard_strategy(state: PipelineState) -> dict[str, Any]:
    """Set cleaning strategy to standard."""
    return {"cleaning_strategy": "standard"}


def set_advanced_strategy(state: PipelineState) -> dict[str, Any]:
    """Set cleaning strategy to advanced."""
    return {"cleaning_strategy": "advanced"}


def healing_router(state: PipelineState) -> str:
    """
    Self-healing router after validation.

    Routes to 'report' if validation passed or retries exhausted,
    otherwise routes to 'set_alternative' for another cleaning attempt.
    """
    passed = state.get("validation_passed", False)
    retry = state.get("retry_count", 0)

    if passed:
        logger.info("[Healer] Validation passed → report")
        return "report"

    if retry < Config.max_retry_attempts:
        logger.warning(
            f"[Healer] Validation FAILED (retry {retry}/{Config.max_retry_attempts}) "
            f"→ switching to alternative strategy"
        )
        return "set_alternative"
    else:
        logger.warning(
            f"[Healer] Validation FAILED after {retry} retries → reporting anyway"
        )
        return "report"


def set_alternative_strategy(state: PipelineState) -> dict[str, Any]:
    """Set cleaning strategy to alternative and compute LLM healing fixes."""
    validation_errors = state.get("validation_errors", [])
    cleaning_log = state.get("cleaning_log", [])
    previous_strategy = state.get("cleaning_strategy", "standard")

    # Build current data stats for the LLM
    cleaned = state.get("cleaned_data")
    current_stats: dict[str, Any] = {}
    if cleaned is not None:
        import pandas as pd
        current_stats = {
            "total_rows": len(cleaned),
            "missing": {
                col: {
                    "count": int(cleaned[col].isna().sum()),
                    "ratio": cleaned[col].isna().sum() / max(len(cleaned), 1),
                }
                for col in cleaned.columns
            },
            "outliers": {},
        }

    healing = _llm_engine.decide_healing_fixes(
        validation_errors, cleaning_log, previous_strategy, current_stats
    )

    logger.info(
        f"[Healer] LLM healing: {healing.get('overall_approach', 'N/A')}"
    )

    return {
        "cleaning_strategy": "alternative",
        "llm_healing_fixes": healing,
    }


# ── Build the graph ────────────────────────────────────────────────────

def build_graph() -> Any:
    """
    Construct and compile the LangGraph pipeline.

    Returns a compiled graph that can be invoked with an initial state dict.
    """
    graph = StateGraph(PipelineState)

    # ── Add nodes ──────────────────────────────────────────────────────
    graph.add_node("ingest", ingest_node)
    graph.add_node("detect_schema", schema_node)
    graph.add_node("assess_quality", quality_node)
    graph.add_node("set_standard", set_standard_strategy)
    graph.add_node("set_advanced", set_advanced_strategy)
    graph.add_node("clean", clean_node)
    graph.add_node("validate", validate_node)
    graph.add_node("set_alternative", set_alternative_strategy)
    graph.add_node("report", report_node)

    # ── Linear edges ───────────────────────────────────────────────────
    graph.set_entry_point("ingest")
    graph.add_edge("ingest", "detect_schema")
    graph.add_edge("detect_schema", "assess_quality")

    # ── Conditional edge 1: quality → standard or advanced ─────────────
    graph.add_conditional_edges(
        "assess_quality",
        quality_router,
        {
            "set_standard": "set_standard",
            "set_advanced": "set_advanced",
        },
    )
    graph.add_edge("set_standard", "clean")
    graph.add_edge("set_advanced", "clean")

    # ── Clean → validate ───────────────────────────────────────────────
    graph.add_edge("clean", "validate")

    # ── Conditional edge 2: validate → report or retry ─────────────────
    graph.add_conditional_edges(
        "validate",
        healing_router,
        {
            "report": "report",
            "set_alternative": "set_alternative",
        },
    )
    graph.add_edge("set_alternative", "clean")

    # ── Report → END ───────────────────────────────────────────────────
    graph.add_edge("report", END)

    # ── Compile ────────────────────────────────────────────────────────
    compiled = graph.compile()
    logger.info("LangGraph pipeline compiled successfully")
    return compiled
