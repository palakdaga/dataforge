"""
Chunked / sampled CSV reader for memory-efficient ingestion.

Handles:
    • Files smaller than SAMPLE_SIZE  → load entirely
    • Files larger  than SAMPLE_SIZE  → random-sample N rows
    • Encoding detection with fallback
    • Malformed rows (skipped, counted)
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

import pandas as pd

from src.config import Config

logger = logging.getLogger(__name__)


def count_rows(path: Path | str, encoding: str = "utf-8") -> int:
    """Fast line count *without* loading the file into a DataFrame."""
    count = 0
    try:
        with open(path, "r", encoding=encoding) as fh:
            for _ in fh:
                count += 1
    except UnicodeDecodeError:
        with open(path, "r", encoding="latin-1") as fh:
            for _ in fh:
                count += 1
    # subtract header row
    return max(count - 1, 0)


def detect_encoding(path: Path | str) -> str:
    """Try utf-8, then latin-1."""
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "r", encoding=enc) as fh:
                fh.read(8192)
            return enc
        except (UnicodeDecodeError, UnicodeError):
            continue
    return "utf-8"  # fallback


def read_csv_smart(
    path: Path | str,
    sample_size: int | None = None,
    chunk_size: int | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Memory-efficient CSV reader.

    If the file has more rows than *sample_size* a random sample is
    drawn **without** loading the entire file.

    Parameters
    ----------
    path : path to CSV file
    sample_size : max rows to keep (default: Config.sample_size)
    chunk_size : read chunk size  (default: Config.chunk_size)

    Returns
    -------
    tuple[pd.DataFrame, str]
        The sampled DataFrame and the detected encoding.
    """
    path = Path(path)
    sample_size = sample_size or Config.sample_size
    chunk_size = chunk_size or Config.chunk_size

    encoding = detect_encoding(path)
    total_rows = count_rows(path, encoding)

    logger.info(f"File has {total_rows:,} rows (encoding={encoding})")

    if total_rows <= sample_size:
        logger.info("Loading entire file …")
        df = pd.read_csv(
            path,
            encoding=encoding,
            on_bad_lines="skip",
            low_memory=False,
        )
        return df, encoding

    # ── Random sampling via skiprows ───────────────────────────────────
    logger.info(
        f"Sampling {sample_size:,} of {total_rows:,} rows …"
    )
    # rows to skip (0-indexed, skip everything except sampled indices)
    # row 0 is the header — never skip it
    keep_indices = sorted(random.sample(range(1, total_rows + 1), sample_size))
    all_indices = set(range(1, total_rows + 1))
    skip_indices = sorted(all_indices - set(keep_indices))

    df = pd.read_csv(
        path,
        encoding=encoding,
        skiprows=skip_indices,
        on_bad_lines="skip",
        low_memory=False,
    )
    logger.info(f"Loaded {len(df):,} rows after sampling")
    return df, encoding
