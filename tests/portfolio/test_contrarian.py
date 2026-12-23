"""Checks for src/portfolio/contrarian.py on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from src.portfolio.contrarian import SIGNAL_COL, add_smoothed_earnings_yield, equity_exposure


def test_exposure_direction_bounds_and_causality():
    dates = pd.date_range("2000-01-31", periods=60, freq="ME")
    erp = np.concatenate([np.linspace(-2, 2, 30), np.linspace(2, -2, 30)])  # up, then down
    df = pd.DataFrame({"trade_date": dates, SIGNAL_COL: erp})
    exposure = pd.Series(equity_exposure(df, dates)).sort_index()

    assert exposure.between(0.50, 1.00).all()
    assert exposure.iloc[25] > exposure.iloc[50], "cheaper (higher ERP) must map to more equity"
    truncated = equity_exposure(df.iloc[:40], dates[:40])
    assert truncated[dates[39]] == pytest.approx(exposure[dates[39]]), "exposure used future data"


def test_smoothed_earnings_yield():
    quarters = pd.date_range("2015-03-31", periods=12, freq="QE")
    df = pd.DataFrame({
        "ticker": "TEST3", "trade_date": quarters, "reference_date": quarters,
        "net_income": np.arange(1, 13) * 100.0, "market_cap": 10_000.0, "selic": 0.05,
    })
    out = add_smoothed_earnings_yield(df, window_quarters=4, min_quarters=2)

    assert out["net_income_smoothed"].iloc[-1] == pytest.approx(1050.0)  # mean(900..1200)
    # both in full BRL: a unit factor here would drown the SELIC term
    assert out["earnings_yield_smoothed"].iloc[-1] == pytest.approx(0.105)
    assert np.isnan(out["net_income_smoothed"].iloc[0]), "one quarter is below min_quarters"
    truncated = add_smoothed_earnings_yield(df.iloc[:8], window_quarters=4, min_quarters=2)
    assert truncated["net_income_smoothed"].iloc[-1] == pytest.approx(out["net_income_smoothed"].iloc[7])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
