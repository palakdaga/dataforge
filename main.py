"""
Multi-Agent Data Cleaning Pipeline — CLI Entry Point.

Usage:
    python main.py                              # uses NYC Taxi test dataset
    python main.py --input path/to/any.csv      # any CSV file
    python main.py --input data.csv --sample 100000  # custom sample size

Output:
    data/processed/<name>_cleaned.csv   — cleaned dataset
    reports/<name>_report.json          — quality report (JSON)
    logs/pipeline_YYYY-MM-DD.log        — pipeline log
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# Load .env before anything else
load_dotenv()

from src.config import Config
from src.graph import build_graph
from src.utils.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Data Cleaning Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="Path to input CSV file. If omitted, uses NYC Taxi test dataset.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help=f"Max rows to process (default: {Config.sample_size:,})",
    )
    parser.add_argument(
        "--format", "-f",
        type=str,
        choices=["csv", "parquet", "both"],
        default="both",
        help="Export format(s) for the cleaned data (default: both).",
    )
    return parser.parse_args()


def ensure_test_data() -> Path:
    """Download NYC Taxi test data if no input file specified."""
    from setup_data import setup_dataset
    return setup_dataset()


def main() -> None:
    args = parse_args()

    # ── Configure ──────────────────────────────────────────────────────
    setup_logging()

    if args.sample:
        Config.sample_size = args.sample

    # ── Resolve input file ─────────────────────────────────────────────
    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"❌ File not found: {input_path}")
            sys.exit(1)
    else:
        print("No --input specified, setting up NYC Taxi test dataset …\n")
        input_path = ensure_test_data()

    print(f"\n📂 Input: {input_path}\n")

    # ── Build and run pipeline ─────────────────────────────────────────
    Config.ensure_directories()
    pipeline = build_graph()

    export_formats = ["csv", "parquet"]
    if args.format == "csv":
        export_formats = ["csv"]
    elif args.format == "parquet":
        export_formats = ["parquet"]

    initial_state = {
        "file_path": str(input_path),
        "export_formats": export_formats,
        "cleaning_log": [],
        "validation_errors": [],
        "errors": [],
        "retry_count": 0,
        "validation_passed": False,
    }

    start = time.time()
    final_state = pipeline.invoke(initial_state)
    elapsed = time.time() - start

    # ── Summary ────────────────────────────────────────────────────────
    print(f"⏱  Pipeline completed in {elapsed:.1f}s")

    if final_state.get("errors"):
        print("\n⚠️  Pipeline errors:")
        for err in final_state["errors"]:
            print(f"   • {err}")

    if final_state.get("llm_insights"):
        print(f"\n💡 LLM Insights:\n   {final_state['llm_insights']}")

    print()


if __name__ == "__main__":
    main()
