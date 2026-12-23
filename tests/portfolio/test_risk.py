"""
test_risk.py -- checks shrinkage_cov against the textbook case for why it's
needed (n_assets > n_samples: raw sample covariance is singular by
construction), then validates conditioning vs raw sample cov on a REAL
trailing window from the real point-in-time liquid universe (proposal §2.5
"Done when").

Needs data/processed/ml_dataset.parquet -- data group.
Run: python tests/portfolio/test_risk.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.build_dataset.paths import OUTPUT_PATH  # noqa: E402
from src.portfolio import universe  # noqa: E402
from src.portfolio.risk import add_cash_row_col, condition_number, is_psd, shrinkage_cov  # noqa: E402


def test_degenerate_case():
    """10 assets, 5 daily observations: a sample covariance from n < p
    observations is rank-deficient (rank <= n-1 = 4 < p = 10) by
    construction -- singular, not just poorly conditioned. Shrinkage must
    still return a full-rank, PSD, well-conditioned matrix."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=5)
    tickers = [f"T{i}" for i in range(10)]
    returns = pd.DataFrame(rng.normal(0, 0.01, (5, 10)), index=dates, columns=tickers)

    raw_cov = returns.cov()
    raw_rank = np.linalg.matrix_rank(raw_cov.to_numpy())
    raw_singular_ok = raw_rank < 10
    assert raw_singular_ok, (
        "raw sample cov is rank-deficient with n_obs < n_assets (as expected)"
        f" -- rank={raw_rank}/10")

    shrunk = shrinkage_cov(returns)
    shrunk_psd_ok = is_psd(shrunk)
    assert shrunk_psd_ok, "shrinkage_cov is PSD even in the degenerate n<p regime"

    shrunk_cond = condition_number(shrunk)
    well_conditioned_ok = np.isfinite(shrunk_cond) and shrunk_cond < 1e6
    assert well_conditioned_ok, (
        "shrinkage_cov is well-conditioned (finite, not huge) despite n<p"
        f" -- condition number={shrunk_cond:.2e}")


def test_empty_window():
    """A 0-row returns window (e.g. a rebalance right at the very start of
    history, before any return can even be computed) must return empty,
    like the 0-column case already does -- not crash inside LedoitWolf."""
    empty = pd.DataFrame(columns=["A", "B", "C"], dtype=float)
    result = shrinkage_cov(empty)
    ok = result.empty
    assert ok, "shrinkage_cov on a 0-row window returns empty instead of crashing"


def test_cash_row_col():
    sigma = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=["A", "B"], columns=["A", "B"])
    with_cash = add_cash_row_col(sigma)
    shape_ok = with_cash.shape == (3, 3) and "cash" in with_cash.columns and "cash" in with_cash.index
    assert shape_ok, "add_cash_row_col adds exactly one row and one column"

    zero_ok = (with_cash.loc["cash"] == 0).all() and (with_cash["cash"] == 0).all()
    assert zero_ok, "cash row and column are exactly zero"

    psd_ok = is_psd(with_cash)
    assert psd_ok, "cash-augmented Σ is still PSD (a zero block can't break it)"


@pytest.mark.skipif(not OUTPUT_PATH.exists(), reason="ml_dataset.parquet not built")
def test_real_window():
    df = pd.read_parquet(OUTPUT_PATH, columns=["ticker", "trade_date", "adj_close", "traded_amount"])
    membership = universe.liquid_universe(df[["ticker", "trade_date", "traded_amount"]], top_n=50)
    reb_dates = universe.rebalance_dates(membership)
    as_of = reb_dates[-2]  # a recent, well-populated rebalance date
    current_universe = universe.universe_at(membership, as_of)

    price_wide = df[df["ticker"].isin(current_universe)].pivot(
        index="trade_date", columns="ticker", values="adj_close"
    ).ffill()
    window = price_wide.loc[:as_of].tail(252).pct_change().iloc[1:]

    shrunk = shrinkage_cov(window)
    raw = window.dropna(axis=1, how="any").cov()

    real_data_ok = shrunk.shape[0] > 10
    assert real_data_ok, (
        f"real window ({as_of.date()}) yields a usable number of assets"
        f" -- {shrunk.shape[0]} assets, {len(window)} trading days")

    psd_ok = is_psd(shrunk)
    assert psd_ok, "shrinkage_cov is PSD on the real window"

    raw_cond = condition_number(raw)
    shrunk_cond = condition_number(shrunk)
    improves_ok = shrunk_cond < raw_cond
    assert improves_ok, (
        "shrinkage improves conditioning vs raw sample cov on the real window"
        f" -- raw={raw_cond:.2e}, shrunk={shrunk_cond:.2e}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
