"""
test_reanalyze.py -- checks for reanalyze.dsr_by_era: slicing a saved
run's series to a cutoff date and recomputing deflated Sharpe on each era.

Fast group (synthetic only). Run: python tests/portfolio/test_reanalyze.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.portfolio.reanalyze import dsr_by_era  # noqa: E402


def test_reanalyze():

    # Two-regime series: a bad first half (negative mean), a clearly good second
    # half (strong positive mean) -- mirrors the pre/post-2011 pattern actually
    # observed (2026-07-26 top_n=50 run: pre=-1.37%, post=+1.51% ann.).
    rng = np.random.default_rng(0)
    dates = pd.date_range("2005-01-01", periods=2000, freq="D")
    bad = rng.normal(-0.001, 0.01, 1000)
    good = rng.normal(0.003, 0.01, 1000)
    series = pd.Series(np.concatenate([bad, good]), index=dates)
    cutoff = dates[1000]

    table = dsr_by_era(series, cutoff, n_trials=16)

    full_n_ok = table["full"]["n"] == 2000
    assert full_n_ok, (
        "full slice keeps every observation"
        f" -- got n={table['full']['n']}")

    since_n_ok = table["since_cutoff"]["n"] == 1000
    assert since_n_ok, (
        "since_cutoff slice keeps only dates >= cutoff"
        f" -- got n={table['since_cutoff']['n']}")

    # The whole point: blending in the bad first half must drag the full-sample
    # DSR below the since_cutoff (good-regime-only) DSR.
    dsr_rises_ok = table["since_cutoff"]["dsr_n"] > table["full"]["dsr_n"]
    assert dsr_rises_ok, (
        "restricting to the good-regime era raises DSR vs the blended full sample"
        f" -- full={table['full']['dsr_n']:.3f}, since_cutoff={table['since_cutoff']['dsr_n']:.3f}")

    # Too few observations in a slice -> None, not a crash or a fabricated stat.
    tiny_cutoff = dates[-1]  # only the very last day qualifies
    tiny_table = dsr_by_era(series, tiny_cutoff, n_trials=16)
    none_ok = tiny_table["since_cutoff"] is None
    assert none_ok, "a slice with < 2 observations returns None instead of crashing"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
