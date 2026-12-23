"""
pipeline.py -- the predict-then-optimize loop: alpha + risk model + optimizer, wired into one
weights_fn for the backtest harness.
"""

import pandas as pd

from src.portfolio.alpha import shrink_alpha
from src.portfolio.optimizer import solve
from src.portfolio.risk import add_cash_row_col, shrinkage_cov

CASH_KEY = "cash"


def scaled_sigma(price_wide: pd.DataFrame, date: pd.Timestamp, universe: list,
                  sigma_window: int, horizon_td: int) -> pd.DataFrame:
    """Covariance over the horizon alpha is expressed in: shrinkage_cov on daily returns, times
    `horizon_td`. Prices are forward-filled up to 5 days (see make_full_weights_fn)."""
    returns_window = (
        price_wide.loc[:date, universe].ffill(limit=5)
        .pct_change(fill_method=None).iloc[1:].tail(sigma_window)
    )
    return shrinkage_cov(returns_window) * horizon_td


def make_full_weights_fn(alpha_by_date: dict, price_wide: pd.DataFrame,
                          sigma_window: int = 252, horizon_td: int = 252,
                          c1=0.0003, c2: float = 0.0, lam: float = 1.0, w_max: float = 1.0,
                          exposure_by_date: dict | None = None, shrink_factor: float = 0.0):
    """
    alpha_by_date: {date: {ticker: alpha}}. Alpha is already an excess return over CDI, so cash
        has alpha 0.
    price_wide: DataFrame[date, ticker] of adj_close. Gaps up to 5 days are filled before the
        risk model: shrinkage_cov drops any column with a NaN, so one market-wide data gap would
        otherwise empty the universe and force a full liquidation. The cap still excludes
        tickers that stopped trading.
    horizon_td: the horizon the labels were built with. Daily covariance is scaled by it
        (Var(H days) ~= H * Var(1 day)); left daily, risk is ~100-300x too small next to alpha
        and the optimizer just chases the largest prediction.
    c1: one-way cost per asset, passed to optimizer.solve().
    exposure_by_date: {date: equity cap} from contrarian.equity_exposure(); the rest goes to CDI.
        None = up to 100% equity.
    shrink_factor: alpha.shrink_alpha() factor applied before optimizing; 0 = off.

    Returns weights_fn(date, universe, state) -> {ticker: weight} for backtest.run_backtest().
    Equal-weights a date with no prediction, or with no ticker that has enough price history.
    """
    def weights_fn(date, universe, state):
        universe = sorted(universe)
        n = len(universe)
        if n == 0:
            return {}
        if date not in alpha_by_date:
            return {t: 1.0 / n for t in universe}

        sigma = scaled_sigma(price_wide, date, universe, sigma_window, horizon_td)
        investable = list(sigma.columns)  # only tickers with a full, gap-free trailing window
        if not investable:
            return {t: 1.0 / n for t in universe}

        preds = alpha_by_date[date]
        alpha_series = pd.Series({**{t: preds.get(t, 0.0) for t in investable}, CASH_KEY: 0.0})
        alpha_series = shrink_alpha(alpha_series, shrink_factor)
        sigma = add_cash_row_col(sigma, cash_key=CASH_KEY)

        prev_w = dict(state["prev_weights"])
        prev_w[CASH_KEY] = 1.0 - sum(prev_w.values())
        w_prev = pd.Series(prev_w)

        max_equity = 1.0 if exposure_by_date is None else exposure_by_date.get(date, 1.0)
        w = solve(alpha_series, sigma, w_prev, c1=c1, c2=c2, lam=lam, w_max=w_max,
                  cash_key=CASH_KEY, max_equity=max_equity)
        return {t: float(w[t]) for t in investable if w.get(t, 0) > 1e-8}

    return weights_fn
