"""
Structured logging configuration.

Sets up dual handlers:
    • Console — coloured, concise
    • File    — full detail with timestamps → logs/pipeline_YYYY-MM-DD.log
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

from src.config import Config

_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure the root logger once.

    Safe to call multiple times — subsequent calls are no-ops.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    Config.ensure_directories()

    root = logging.getLogger()
    root.setLevel(level)

    # ── Console handler ────────────────────────────────────────────────
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console_fmt = logging.Formatter(
        "%(asctime)s │ %(levelname)-7s │ %(name)-25s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    console.setFormatter(console_fmt)
    root.addHandler(console)

    # ── File handler ───────────────────────────────────────────────────
    log_file = Config.logs_dir / f"pipeline_{datetime.now():%Y-%m-%d}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s │ %(levelname)-7s │ %(name)-25s │ %(message)s",
    )
    file_handler.setFormatter(file_fmt)
    root.addHandler(file_handler)

    logging.getLogger().info(f"Logging initialised → {log_file}")
