"""
BaseAgent — abstract base class for all pipeline agents.

Rules every agent must follow:
    1. Pure function: state in → state-update dict out.
    2. Never mutate the input state directly.
    3. Never raise exceptions to the caller — catch and store in
       state["errors"].
    4. Always log entry / exit.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from src.state import PipelineState


class BaseAgent(ABC):
    """
    Abstract base for pipeline agents.

    Subclasses implement ``name`` (property) and ``execute`` (method).
    The public ``run`` method wraps ``execute`` with error handling
    and logging so that individual agents can focus on domain logic.
    """

    def __init__(self) -> None:
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── Public entry point ─────────────────────────────────────────────

    def run(self, state: PipelineState) -> dict[str, Any]:
        """
        Execute the agent with an automatic error boundary.

        Returns a dict of state updates (only keys this agent modifies).
        """
        self.logger.info("━" * 50)
        self.logger.info(f"[{self.name}] Starting …")
        try:
            result = self.execute(state)
            self.logger.info(f"[{self.name}] Completed ✓")
            return result
        except Exception as exc:
            self.logger.error(f"[{self.name}] FAILED — {exc}", exc_info=True)
            errors: list[str] = list(state.get("errors") or [])
            errors.append(f"[{self.name}] {exc}")
            return {"errors": errors}

    # ── Abstract interface ─────────────────────────────────────────────

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable agent name (e.g. 'Ingestion Agent')."""
        ...

    @abstractmethod
    def execute(self, state: PipelineState) -> dict[str, Any]:
        """
        Core agent logic.

        Must return a dict containing **only** the state keys this
        agent is responsible for updating.
        """
        ...
