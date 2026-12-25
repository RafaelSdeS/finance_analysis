"""
build_top50_universe.py — point-in-time top-50-by-volume universe filter.

At each quarterly rebalance, rank tickers by traded_amount over the trailing 252 trading days (up
to that date only) and lock the top 50 until the next one. Delisted names stay in for the periods
they qualified, and no date sees future volume. Used through src/portfolio/universe.py.
"""

import pandas as pd

TOP_N = 50
TRAILING_DAYS = 252
REBALANCE_FREQ = "Q"  # ponytail: quarterly; pass "A" for annual
TOLERANCE_DAYS = 30  # a ticker with no trade in the last N days isn't "currently trading" at rebalance


def build_top50_membership(df: pd.DataFrame, top_n=TOP_N, trailing_days=TRAILING_DAYS,
                            rebalance_freq=REBALANCE_FREQ, tolerance_days=TOLERANCE_DAYS) -> pd.DataFrame:
    """Return the (ticker, period_id, start, end) membership table — one row
    per ticker per locked rebalance period it qualified for."""
    df = df[["ticker", "trade_date", "traded_amount"]].sort_values(["ticker", "trade_date"])
    trail_amt = df.groupby("ticker")["traded_amount"].transform(
        lambda s: s.rolling(trailing_days, min_periods=trailing_days).sum()
    )

    all_dates = df["trade_date"].drop_duplicates().sort_values()
    rebalance_dates = all_dates.groupby(all_dates.dt.to_period(rebalance_freq)).max().reset_index(drop=True)
    periods = pd.DataFrame({"start": rebalance_dates}).reset_index(drop=True)
    periods["period_id"] = periods.index
    periods["end"] = periods["start"].shift(-1).fillna(df["trade_date"].max() + pd.Timedelta(days=1))

    snap_source = df.assign(trail_amt=trail_amt).dropna(subset=["trail_amt"]).sort_values("trade_date")
    cross = periods[["start", "period_id"]].merge(
        pd.DataFrame({"ticker": df["ticker"].unique()}), how="cross"
    ).rename(columns={"start": "trade_date"}).sort_values("trade_date")

    snaps = pd.merge_asof(
        cross, snap_source[["ticker", "trade_date", "trail_amt"]],
        on="trade_date", by="ticker", direction="backward",
        tolerance=pd.Timedelta(days=tolerance_days),
    )

    membership = (
        snaps.dropna(subset=["trail_amt"])
        .sort_values("trail_amt", ascending=False)
        .groupby("period_id")
        .head(top_n)[["period_id", "ticker"]]
        .merge(periods[["period_id", "start", "end"]], on="period_id")
    )
    return membership.sort_values(["ticker", "start"]).reset_index(drop=True)


def filter_to_top50_universe(df: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """Rows of df whose (ticker, trade_date) falls in a period the ticker qualified for. Matches on
    the key columns only: tagging the whole ~165-column frame doubles peak memory."""
    key = df[["ticker", "trade_date"]].sort_values("trade_date").reset_index()
    periods = membership[["period_id", "start"]].drop_duplicates().sort_values("start")
    tagged = pd.merge_asof(key, periods, left_on="trade_date", right_on="start", direction="backward")
    member_idx = pd.MultiIndex.from_frame(membership[["period_id", "ticker"]])
    in_universe = pd.MultiIndex.from_frame(tagged[["period_id", "ticker"]]).isin(member_idx)
    keep_idx = tagged.loc[in_universe, "index"]
    return df.loc[keep_idx].sort_values("trade_date").reset_index(drop=True)
