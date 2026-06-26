"""
Dataset setup — downloads NYC Yellow Taxi Trip Records for testing.

Fetches a single month of Parquet data, converts to CSV, samples
rows, and injects synthetic quality issues to demonstrate cleaning.

Usage:
    python setup_data.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import Config

# ── Configuration ──────────────────────────────────────────────────────

PARQUET_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_2024-01.parquet"
)
SAMPLE_ROWS = 200_000
OUTPUT_NAME = "nyc_taxi_sample.csv"


def download_parquet(url: str, dest: Path) -> None:
    """Download a file with progress indication."""
    print(f"📥 Downloading {url} …")
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    downloaded = 0
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = downloaded / total * 100
                print(f"\r   {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.0f}%)", end="")
    print("\n   ✓ Download complete")


def inject_quality_issues(df: pd.DataFrame) -> pd.DataFrame:
    """
    Inject synthetic data quality issues for testing:
        • Random missing values (~5 % extra)
        • Duplicate rows (~1 %)
        • Outliers (extreme fare amounts)
        • Invalid coordinates
    """
    rng = np.random.default_rng(42)
    n = len(df)
    print(f"🔧 Injecting synthetic quality issues into {n:,} rows …")

    # 1. Missing values — randomly null out ~5 % of cells in select columns
    cols_to_nullify = [c for c in df.columns if df[c].dtype in ("float64", "int64")]
    for col in cols_to_nullify[:5]:
        mask = rng.random(n) < 0.05
        df.loc[mask, col] = np.nan
    print("   • Added ~5% missing values to numerical columns")

    # 2. Duplicates — copy ~1 % of rows
    dup_idx = rng.choice(n, size=int(n * 0.01), replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    print(f"   • Added {len(dup_idx):,} duplicate rows")

    # 3. Outliers — extreme fare amounts
    if "fare_amount" in df.columns:
        outlier_idx = rng.choice(len(df), size=50, replace=False)
        df.loc[outlier_idx, "fare_amount"] = rng.uniform(5000, 10000, size=50)
        print("   • Added 50 extreme fare outliers")

    # 4. Invalid coordinates
    if "pickup_longitude" in df.columns:
        bad_idx = rng.choice(len(df), size=30, replace=False)
        df.loc[bad_idx, "pickup_longitude"] = rng.uniform(100, 200, size=30)
        print("   • Added 30 invalid coordinate values")

    return df


def setup_dataset() -> Path:
    """
    Main setup function:
        1. Download Parquet (if not cached)
        2. Sample rows
        3. Inject quality issues
        4. Save as CSV
    """
    Config.ensure_directories()

    output_csv = Config.raw_data_dir / OUTPUT_NAME
    parquet_cache = Config.raw_data_dir / "yellow_tripdata_2024-01.parquet"

    if output_csv.exists():
        print(f"✅ Dataset already exists: {output_csv}")
        return output_csv

    # Download
    if not parquet_cache.exists():
        download_parquet(PARQUET_URL, parquet_cache)
    else:
        print(f"✅ Using cached Parquet: {parquet_cache}")

    # Load & sample
    print(f"📦 Loading Parquet and sampling {SAMPLE_ROWS:,} rows …")
    df = pd.read_parquet(parquet_cache)
    print(f"   Full dataset: {len(df):,} rows × {len(df.columns)} columns")

    if len(df) > SAMPLE_ROWS:
        df = df.sample(n=SAMPLE_ROWS, random_state=42).reset_index(drop=True)
    print(f"   Sampled: {len(df):,} rows")

    # Inject quality issues
    df = inject_quality_issues(df)

    # Save
    df.to_csv(output_csv, index=False)
    print(f"✅ Saved test dataset → {output_csv}")
    print(f"   Final size: {len(df):,} rows × {len(df.columns)} columns")

    return output_csv


if __name__ == "__main__":
    setup_dataset()
