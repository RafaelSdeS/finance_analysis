"""
paths.py — paths for the dataset build. Raw paths belong to data_collection/config.py and are
re-exported here.
"""

from pathlib import Path

from src.data_collection.config import (
    PRICES_DIR,
    FUND_DIR as FUNDAMENTALS_DIR,
    COMPANY_INFO_PATH,
    MACRO_DIR,
    DIVIDENDS_DIR,
    CORP_EVENTS_PATH as CORPORATE_EVENTS_PATH,
    CONTINUITY_PATH,
    US_PRICES_DIR, US_FUNDAMENTALS_DIR, US_DIVIDENDS_DIR, US_MACRO_DIR,
    US_COMPANY_INFO_PATH,
)
from src.data_collection.cvm.crosswalk import CROSSWALK_PATH as CVM_CROSSWALK_PATH
from src.data_collection.cvm.delistings import OUTPUT_PATH as DELIST_EVENTS_PATH
from src.data_collection.cvm.filing_dates import OUTPUT_PATH as FILING_DATES_PATH

__all__ = [
    "PRICES_DIR", "FUNDAMENTALS_DIR", "COMPANY_INFO_PATH", "MACRO_DIR",
    "DIVIDENDS_DIR", "CORPORATE_EVENTS_PATH", "CVM_CROSSWALK_PATH",
    "FILING_DATES_PATH", "CONTINUITY_PATH", "DELIST_EVENTS_PATH", "TERMINAL_EVENTS_PATH",
    "US_PRICES_DIR", "US_FUNDAMENTALS_DIR", "US_DIVIDENDS_DIR", "US_MACRO_DIR",
    "US_COMPANY_INFO_PATH",
    "OUTPUT_PATH", "SPLIT_CONFIG_PATH", "FROZEN_SPLIT_PATH",
    "US_OUTPUT_PATH", "US_SPLIT_CONFIG_PATH",
]

ROOT = Path(__file__).resolve().parents[2]

# --- This module's own concern: build output ---
OUTPUT_PATH = ROOT / "data/processed/ml_dataset.parquet"
SPLIT_CONFIG_PATH = ROOT / "data/processed/split_config.json"
# BR train/val boundaries, fixed and versioned as code.
FROZEN_SPLIT_PATH = Path(__file__).with_name("frozen_split.json")

# Realized payoff for tickers that die inside the built panel (terminal_events.py).
TERMINAL_EVENTS_PATH = ROOT / "data/processed/terminal_events.parquet"

# US equities (docs/US_DATASET_BUILD_PLAN.md) -- separate raw tree, separate output.
US_OUTPUT_PATH = ROOT / "data/processed/us_ml_dataset.parquet"
US_SPLIT_CONFIG_PATH = ROOT / "data/processed/us_split_config.json"
