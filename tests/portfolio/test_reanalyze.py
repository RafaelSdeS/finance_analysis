"""
test_reanalyze.py -- reanalyze.dsr_stats on synthetic series.
"""

import numpy as np
import pandas as pd

from src.portfolio.reanalyze import dsr_stats


def test_dsr_stats():
    # a losing first half and a clearly winning second half
    rng = np.random.default_rng(0)
    dates = pd.date_range("2005-01-01", periods=2000, freq="D")
    series = pd.Series(np.concatenate([rng.normal(-0.001, 0.01, 1000), rng.normal(0.003, 0.01, 1000)]), index=dates)

    full, good = dsr_stats(series, n_trials=16), dsr_stats(series[dates[1000]:], n_trials=16)
    assert (full["n"], good["n"]) == (2000, 1000)
    assert good["dsr_n"] > full["dsr_n"]
    assert good["dsr_n"] <= good["psr_1"]  # more trials never help

    assert dsr_stats(series.iloc[-1:], n_trials=16) is None
