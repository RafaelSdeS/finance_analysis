"""
test_refresh_tail_only.py
==========================
Self-check for the fast-refresh path added 2026-08-12 (no network; mocks
every internal that touches yfinance/disk):

  - _prices_fetch_start(tail_only=True) fetches only from TAIL_OVERLAP_DAYS
    before the last stored row on, once the on-disk yfinance-era span is trusted (>= TRUSTED_MIN_YF_ROWS).
  - tail_only=False still reproduces the old full-yfinance-era-refetch
    behavior byte for byte (regression guard).
  - a THIN on-disk file (below TRUSTED_MIN_YF_ROWS) falls through to the deep
    floor even with tail_only=True -- the one branch that could silently
    regress and permanently truncate a ticker's history.
"""

import tempfile
from pathlib import Path

import pandas as pd

from src.data_collection.yf import _common as common


def _write_prices_fixture(path, dates, num_trades_nan=True):
    pd.DataFrame({
        "trade_date": pd.to_datetime(dates),
        "num_trades": [float("nan") if num_trades_nan else 1.0] * len(dates),
    }).to_parquet(path, index=False)


def test_tail_only_true_starts_near_the_last_stored_row():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "AAPL.parquet"
        dates = pd.bdate_range("2026-01-01", periods=common.TRUSTED_MIN_YF_ROWS + 60)
        _write_prices_fixture(path, dates)

        start = common._prices_fetch_start({}, "AAPL", path, tail_only=True)
        expected = str((dates.max() - pd.Timedelta(days=common.TAIL_OVERLAP_DAYS)).date())
        assert start == expected, f"expected {expected}, got {start}"
    print("OK: tail_only=True starts TAIL_OVERLAP_DAYS before the last stored row")


def test_tail_only_false_still_starts_at_earliest_yfinance_row():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "AAPL.parquet"
        dates = pd.bdate_range("2026-01-01", periods=common.TRUSTED_MIN_YF_ROWS + 5)
        _write_prices_fixture(path, dates)

        start = common._prices_fetch_start({}, "AAPL", path)  # tail_only defaults False
        expected = str(dates.min().date())
        assert start == expected, f"expected {expected}, got {start}"
    print("OK: tail_only=False (default) is unchanged -- refetches the whole yfinance era")


def test_thin_file_ignores_tail_only_and_falls_back_to_floor():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "GRTX.parquet"
        dates = pd.bdate_range("2026-01-01", periods=common.TRUSTED_MIN_YF_ROWS - 1)  # below trust floor
        _write_prices_fixture(path, dates)

        start = common._prices_fetch_start({}, "GRTX", path, floor="1900-01-01", tail_only=True)
        assert start == "1900-01-01", \
            f"a thin/possibly-truncated file must ignore tail_only and use the deep floor, got {start}"
    print("OK: a thin on-disk span ignores tail_only=True and still refetches from the floor")
