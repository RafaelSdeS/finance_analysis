"""
cagr_handler.py — 5-year CAGR of earnings and revenue.

Vendor values are used where they exist; the rest is computed from fundamentals. A negative or
zero base year has no CAGR: the value stays null and a flag column records it.

As a script, prints the columns of one ticker:
    python src/build_dataset/cagr_handler.py --ticker PETR4
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _anchor_periods(df: pd.DataFrame, anchor_month) -> pd.Series:
    """Group id that increments at each anchor row, so an anchor and the quarters after it share
    one id. Group 0 is whatever precedes the first anchor. anchor_month=None makes every row its
    own anchor."""
    if anchor_month is None:
        is_anchor = pd.Series(True, index=df.index)
    else:
        is_anchor = df["reference_date"].dt.month == anchor_month
    return is_anchor.cumsum()


def calc_annual_cagr(df: pd.DataFrame, col: str, lookback: int = 20, anchor_month=12) -> pd.Series:
    """
    CAGR at anchor rows, held through the following quarters until the next anchor.

    anchor_month: fiscal-year-end month. 12 for BR: the value changes
        once a year. None (US) anchors every quarter, because fiscal year ends vary by company
        and there is no reliable column for them.
    lookback: quarters to look back (20 = 5 years).

    NaN where the anchor's base year is invalid; never carried over from an older anchor.
    """
    values = df[col].to_numpy()
    result = np.full(len(values), np.nan, dtype=np.float64)
    if anchor_month is None:
        is_anchor = np.full(len(values), True)
    else:
        is_anchor = (df["reference_date"].dt.month == anchor_month).to_numpy()

    v_now = values[lookback:]
    v_ago = values[:-lookback]

    # Only anchor rows may hold a value, or another quarter's number could fill the slot of an
    # anchor whose base is invalid. lookback is in quarters, the exponent in years.
    years = lookback / 4
    valid = ((v_now > 0) & (v_ago > 0) & (~np.isnan(v_now)) & (~np.isnan(v_ago))
             & is_anchor[lookback:])
    result[lookback:][valid] = ((v_now[valid] / v_ago[valid]) ** (1 / years) - 1) * 100

    # "first" within each period is the anchor's own value, number or NaN. ffill() would skip
    # an invalid anchor and reuse last year's.
    period = _anchor_periods(df, anchor_month)
    return pd.Series(result, index=df.index).groupby(period).transform("first")


def had_negative_base(df: pd.DataFrame, col: str, lookback: int = 20, anchor_month=12) -> pd.Series:
    """1 where the active anchor's base year was zero, negative or missing, else 0. Anchored
    like calc_annual_cagr, so both always describe the same base year."""
    values = df[col].to_numpy()
    if anchor_month is None:
        is_anchor = np.full(len(values), True)
    else:
        is_anchor = (df["reference_date"].dt.month == anchor_month).to_numpy()
    flag = np.full(len(values), np.nan)

    v_ago = values[:-lookback]
    at_anchor = is_anchor[lookback:]
    flag[lookback:][at_anchor] = ((v_ago <= 0) | np.isnan(v_ago))[at_anchor]

    period = _anchor_periods(df, anchor_month)
    result = pd.Series(flag, index=df.index).groupby(period).transform("first")
    return result.fillna(0).astype(int)


def fill_cagr_columns(df: pd.DataFrame, anchor_month=12) -> pd.DataFrame:
    """
    Add cagr_{earnings,revenue}_5y_final (vendor value, else computed, else NaN) and
    had_negative_earnings_5y. Uses net_income, net_revenue and reference_date, plus
    cagr_{earnings,revenue}_5y where BolsAI supplied them. anchor_month: see calc_annual_cagr.
    """
    df = df.sort_values("reference_date").reset_index(drop=True)
    df["had_negative_earnings_5y"] = had_negative_base(df, "net_income", anchor_month=anchor_month)
    for col, source in (("cagr_earnings_5y", "net_income"), ("cagr_revenue_5y", "net_revenue")):
        computed = calc_annual_cagr(df, source, anchor_month=anchor_month)
        df[f"{col}_final"] = df[col].combine_first(computed) if col in df.columns else computed
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print the CAGR columns of one BR ticker.")
    parser.add_argument("--ticker", default="PETR4")
    path = Path(__file__).resolve().parents[2] / f"data/raw/br/fundamentals/{parser.parse_args().ticker}.parquet"
    table = fill_cagr_columns(pd.read_parquet(path))
    print(table[["reference_date", "net_income", "cagr_earnings_5y_final", "had_negative_earnings_5y",
                 "net_revenue", "cagr_revenue_5y_final"]].to_string(index=False, float_format="{:.2f}".format))
