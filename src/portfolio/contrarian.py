"""
contrarian.py -- Layer 2: the "buy at the sound of cannons, sell at the sound of violins"
cash/equity overlay.

Deliberately not a learned model: with ~3 crisis episodes in the sample, a regime classifier
overfits by construction. ML stays on stock selection; this is a 1-parameter economic rule:

    signal_t = median over the current universe of `earnings_yield_vs_selic`
               (aggregate equity risk premium; SELIC ~= CDI)
    z_t      = causal rolling z-score of signal_t over the trailing `window` periods
    exposure = clip(base + k * z_t, floor, ceil)     -> total equity weight cap

Stocks cheap vs the carry -> z>0 -> more equity (cannons); expensive -> z<0 -> CDI (violins).

Rolling, not expanding: an expanding mean follows a slow, sustained decline down and hides how
unusual it is by the time it matters.

The band is gentle: base=0.75, floor=0.50, ceil=1.00, so never below 50% equity and never
levered. k=0.15 saturates it around +/-1.7 sigma. The residual (1 - exposure) goes to CDI via
the optimizer's cash asset.
"""

import numpy as np
import pandas as pd

SIGNAL_COL = "earnings_yield_vs_selic"

SMOOTHED_SIGNAL_COL = "earnings_yield_vs_selic_smoothed"
SMOOTHED_WINDOW_QUARTERS = 20   # 5y of filings, same convention as
SMOOTHED_MIN_QUARTERS = 8       # build_dataset/features.py's FUND_ZHIST_*

INPUT_COLS = ("net_income", "market_cap", "reference_date", "selic", SIGNAL_COL)


def add_smoothed_earnings_yield(df: pd.DataFrame, window_quarters: int = SMOOTHED_WINDOW_QUARTERS,
                                 min_quarters: int = SMOOTHED_MIN_QUARTERS) -> pd.DataFrame:
    """CAPE-style smoothing. Point-in-time `earnings_yield` uses only the last filing, so in
    an earnings recession profit falls as fast as price and P/E never looks cheap even as the
    market crashes. This averages net_income over a trailing window of FILINGS (not days:
    fundamentals are quarterly values repeated across daily rows) and divides by the
    daily-re-anchored market_cap.

    Pass each ticker's whole history, not just its rows inside the universe, or the window
    averages only the filings made while it was in. Needs ticker, reference_date, net_income,
    market_cap and selic. Adds `net_income_smoothed`, `earnings_yield_smoothed` and
    `earnings_yield_vs_selic_smoothed` to `df` itself, and returns it.
    """
    key = ["ticker", "reference_date"]
    # rows before the first filing have no reference_date: they must not count as a filing
    filings = df[[*key, "net_income"]].dropna(subset=["reference_date"]).drop_duplicates(key).sort_values(key)
    filings["net_income_smoothed"] = filings.groupby("ticker")["net_income"].transform(
        lambda s: s.rolling(window_quarters, min_periods=min_quarters).mean())
    df["net_income_smoothed"] = df[key].merge(
        filings.drop(columns="net_income"), on=key, how="left")["net_income_smoothed"].to_numpy()
    df["earnings_yield_smoothed"] = df["net_income_smoothed"] / df["market_cap"]
    selic_annualized = (1 + df["selic"] / 100) ** 252 - 1
    df[SMOOTHED_SIGNAL_COL] = df["earnings_yield_smoothed"] - selic_annualized
    return df


def equity_exposure(df: pd.DataFrame, reb_dates: pd.DatetimeIndex,
                     col: str = SIGNAL_COL, base: float = 0.75, k: float = 0.15,
                     floor: float = 0.50, ceil: float = 1.00,
                     window: int = 20, min_periods: int = 12) -> dict:
    """
    df: the universe-restricted dataset; needs `trade_date` and `col`. The per-date median of
        `col` is the aggregate ERP (members only, since df is already restricted).
    reb_dates: the rebalance calendar (universe.rebalance_dates()).
    window, min_periods: in REBALANCE PERIODS (quarterly by default, so 20 ~= 5y).

    Returns {rebalance_date: cap in [floor, ceil]} for optimizer.solve(max_equity=...).
    Warm-up dates (< min_periods of history) get the neutral `base`.

    Causal: at date t the window only includes dates <= t. Tune `k` against realized exposure
    swings, not in-sample Sharpe.
    """
    daily = df.groupby("trade_date")[col].median().sort_index()
    # value known as of each rebalance date (last observation <= that date)
    erp = daily.reindex(daily.index.union(reb_dates)).ffill().reindex(reb_dates)
    roll = erp.rolling(window=window, min_periods=min_periods)
    mu = roll.mean()
    sd = roll.std()
    z = (erp - mu) / sd.replace(0.0, np.nan)
    capped = (base + k * z).clip(floor, ceil)
    fallback_frac = capped.isna().mean()
    if fallback_frac > 0:
        print(f"  equity_exposure: {fallback_frac:.0%} of {len(capped)} rebalance dates had no "
              f"{col!r} history yet and fell back to base={base:.0%} -- a high fraction here means "
              "the overlay was mostly a flat cash weight, not an active signal, over that span")
    return capped.fillna(base).to_dict()


def smoothed_exposure(df: pd.DataFrame, reb_dates: pd.DatetimeIndex) -> dict:
    """equity_exposure() on the smoothed signal load_panel() adds, the one the drivers trade: the
    raw one was found to be mistimed (PORTFOLIO_IMPROVEMENT_PLAN.md, Phase 3.1)."""
    print("Computing contrarian equity exposure (smoothed earnings yield vs SELIC)...")
    exposure = equity_exposure(df, reb_dates, col=SMOOTHED_SIGNAL_COL)
    exp = pd.Series(exposure)
    print(f"  exposure: {exp.min():.0%}..{exp.max():.0%} (median {exp.median():.0%}) across {len(exp)} rebalances")
    return exposure
