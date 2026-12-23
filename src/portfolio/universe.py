"""
universe.py -- point-in-time liquid universe for the backtest; a thin wrapper over
build_dataset/build_top50_universe.py.
"""

import pandas as pd

from src.build_dataset.build_top50_universe import build_top50_membership, filter_to_top50_universe


def liquid_universe(df: pd.DataFrame, top_n: int = 50, rebalance_freq: str = "Q") -> pd.DataFrame:
    """One row per (ticker, period) it qualified for, by traded_amount over the 252 trading days
    before the rebalance. `df` needs ticker, trade_date, traded_amount."""
    return build_top50_membership(df, top_n=top_n, rebalance_freq=rebalance_freq)


def restrict_to_universe(df: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """Rows of `df` in periods the ticker qualified for, so the model trains on the same universe
    it trades."""
    return filter_to_top50_universe(df, membership)


def rebalance_dates(membership: pd.DataFrame) -> pd.DatetimeIndex:
    """The membership table's period-start dates ARE the rebalance calendar
    -- reuse them, don't recompute a separate date grid (proposal §7 note)."""
    return pd.DatetimeIndex(sorted(membership["start"].unique()))


def universe_at(membership: pd.DataFrame, date: pd.Timestamp) -> set:
    """Tickers qualified for the period covering `date` (start <= date < end)."""
    hit = membership[(membership["start"] <= date) & (date < membership["end"])]
    return set(hit["ticker"])
