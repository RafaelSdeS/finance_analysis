"""
cagr_handler.py — 5-year CAGR of earnings and revenue.

Vendor values are used where they exist; the rest is computed from fundamentals. A negative or
zero base year has no CAGR: the value stays null and a flag column records it.

As a script, prints a report for one ticker:
    python src/build_dataset/cagr_handler.py --ticker PETR4 [--output report.txt]
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path


# =============================================================================
# CAGR CALCULATION FUNCTIONS
# =============================================================================

def cagr_standard(v_now: float, v_ago: float, years: int = 5) -> float:
    """((v_now / v_ago) ** (1/years) - 1) * 100, NaN if either value is missing or not positive."""
    if pd.isna(v_now) or pd.isna(v_ago) or v_ago <= 0 or v_now <= 0:
        return np.nan
    return ((v_now / v_ago) ** (1 / years) - 1) * 100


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

    anchor_month: fiscal-year-end month. 12 for BR (CVM mandates December): the value changes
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
    cagr_{earnings,revenue}_5y when present. anchor_month: see calc_annual_cagr.
    """
    df = df.copy()
    df = df.sort_values("reference_date").reset_index(drop=True)

    if "net_income" in df.columns:
        df["cagr_earnings_calc"] = calc_annual_cagr(df, "net_income", anchor_month=anchor_month)
        df["had_negative_earnings"] = had_negative_base(df, "net_income", anchor_month=anchor_month)
    else:
        df["cagr_earnings_calc"] = np.nan
        df["had_negative_earnings"] = 0

    if "net_revenue" in df.columns:
        df["cagr_revenue_calc"] = calc_annual_cagr(df, "net_revenue", anchor_month=anchor_month)
    else:
        df["cagr_revenue_calc"] = np.nan
    
    # vendor value first
    if "cagr_earnings_5y" in df.columns:
        df["cagr_earnings_5y_final"] = df["cagr_earnings_5y"].combine_first(
            df["cagr_earnings_calc"]
        )
    else:
        df["cagr_earnings_5y_final"] = df["cagr_earnings_calc"]
    
    if "cagr_revenue_5y" in df.columns:
        df["cagr_revenue_5y_final"] = df["cagr_revenue_5y"].combine_first(
            df["cagr_revenue_calc"]
        )
    else:
        df["cagr_revenue_5y_final"] = df["cagr_revenue_calc"]
    
    df = df.rename(columns={"had_negative_earnings": "had_negative_earnings_5y"})
    
    temp_cols = [c for c in df.columns if c.endswith("_calc")]
    df = df.drop(columns=temp_cols)
    
    return df


# =============================================================================
# STATISTICS & REPORTING
# =============================================================================

def get_cagr_statistics(df: pd.DataFrame) -> dict:
    """Coverage gained by filling, vendor vs. computed where both exist, and sanity checks."""
    stats = {}
    
    # Coverage improvement
    if "cagr_earnings_5y" in df.columns and "cagr_earnings_5y_final" in df.columns:
        before = df["cagr_earnings_5y"].notna().sum()
        after = df["cagr_earnings_5y_final"].notna().sum()
        stats["earnings_null_reduction"] = {
            "before": df["cagr_earnings_5y"].isna().sum(),
            "after": df["cagr_earnings_5y_final"].isna().sum(),
            "filled": after - before,
        }
    
    if "cagr_revenue_5y" in df.columns and "cagr_revenue_5y_final" in df.columns:
        before = df["cagr_revenue_5y"].notna().sum()
        after = df["cagr_revenue_5y_final"].notna().sum()
        stats["revenue_null_reduction"] = {
            "before": df["cagr_revenue_5y"].isna().sum(),
            "after": df["cagr_revenue_5y_final"].isna().sum(),
            "filled": after - before,
        }
    
    # Comparison where both exist
    if "cagr_earnings_5y" in df.columns and "cagr_earnings_calc" in df.columns:
        both = df[
            df["cagr_earnings_5y"].notna() & df["cagr_earnings_calc"].notna()
        ].copy()
        if not both.empty:
            both["diff"] = (both["cagr_earnings_5y"] - both["cagr_earnings_calc"]).abs()
            stats["earnings_comparison"] = {
                "count": len(both),
                "mean_diff": both["diff"].mean(),
                "max_diff": both["diff"].max(),
                "std_diff": both["diff"].std(),
            }
    
    # Sanity checks
    if "cagr_earnings_5y_final" in df.columns:
        final = df["cagr_earnings_5y_final"].dropna()
        if len(final) > 0:
            stats["earnings_sanity"] = {
                "count": len(final),
                "mean": final.mean(),
                "median": final.median(),
                "min": final.min(),
                "max": final.max(),
                "outliers_gt_100": (final > 100).sum(),
                "outliers_lt_neg_100": (final < -100).sum(),
            }
    
    if "cagr_revenue_5y_final" in df.columns:
        final = df["cagr_revenue_5y_final"].dropna()
        if len(final) > 0:
            stats["revenue_sanity"] = {
                "count": len(final),
                "mean": final.mean(),
                "median": final.median(),
                "min": final.min(),
                "max": final.max(),
                "outliers_gt_100": (final > 100).sum(),
            }
    
    return stats


# =============================================================================
# CLI SCRIPT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Calculate and validate CAGR values from fundamentals."
    )
    parser.add_argument("--ticker", default="PETR4", help="Ticker symbol")
    parser.add_argument("--fund-dir", default=Path(__file__).resolve().parents[2] / "data/raw/br/fundamentals",
                        help="Fundamentals data directory")
    parser.add_argument("--output", help="Output report file (optional)")
    args = parser.parse_args()
    
    fund_path = Path(args.fund_dir) / f"{args.ticker}.parquet"
    
    if not fund_path.exists():
        print(f"Error: {fund_path} not found")
        return 1
    
    # Load and process
    df = pd.read_parquet(fund_path)
    df = df.sort_values("reference_date").reset_index(drop=True)
    
    print(f"\nTicker: {args.ticker}")
    print(f"Quarters: {len(df)}")
    print(f"Range: {df['reference_date'].min().date()} → {df['reference_date'].max().date()}")
    print()
    
    # Fill CAGR
    df = fill_cagr_columns(df)
    
    # Get statistics
    stats = get_cagr_statistics(df)
    
    # Print coverage
    print("=" * 70)
    print("NULL COVERAGE")
    print("=" * 70)
    
    if "earnings_null_reduction" in stats:
        s = stats["earnings_null_reduction"]
        print(f"cagr_earnings_5y:")
        print(f"  Before filling: {s['before']} nulls")
        print(f"  After filling:  {s['after']} nulls")
        print(f"  Filled: {s['filled']}")
    
    if "revenue_null_reduction" in stats:
        s = stats["revenue_null_reduction"]
        print(f"\ncagr_revenue_5y:")
        print(f"  Before filling: {s['before']} nulls")
        print(f"  After filling:  {s['after']} nulls")
        print(f"  Filled: {s['filled']}")
    
    # Print comparison
    if "earnings_comparison" in stats:
        print()
        print("=" * 70)
        print("VALIDATION (Bolsai vs Calculated where both exist)")
        print("=" * 70)
        s = stats["earnings_comparison"]
        print(f"Overlapping rows: {s['count']}")
        print(f"Mean absolute difference: {s['mean_diff']:.4f}%")
        print(f"Max difference: {s['max_diff']:.4f}%")
        print(f"Std deviation: {s['std_diff']:.4f}%")
    
    # Print sanity checks
    if "earnings_sanity" in stats:
        print()
        print("=" * 70)
        print("EARNINGS CAGR SANITY CHECK")
        print("=" * 70)
        s = stats["earnings_sanity"]
        print(f"Non-null values: {s['count']}")
        print(f"Mean: {s['mean']:.2f}%")
        print(f"Median: {s['median']:.2f}%")
        print(f"Range: {s['min']:.2f}% → {s['max']:.2f}%")
        print(f"Extreme high (>100%): {s['outliers_gt_100']}")
        print(f"Extreme low (<-100%): {s['outliers_lt_neg_100']}")
    
    if "revenue_sanity" in stats:
        print()
        print("=" * 70)
        print("REVENUE CAGR SANITY CHECK")
        print("=" * 70)
        s = stats["revenue_sanity"]
        print(f"Non-null values: {s['count']}")
        print(f"Mean: {s['mean']:.2f}%")
        print(f"Median: {s['median']:.2f}%")
        print(f"Range: {s['min']:.2f}% → {s['max']:.2f}%")
        print(f"Extreme high (>100%): {s['outliers_gt_100']}")
    
    # Print full table
    pd.set_option("display.float_format", "{:.2f}".format)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 150)
    
    print()
    print("=" * 160)
    print("FULL TABLE")
    print("=" * 160)
    
    display_cols = [
        "reference_date",
        "net_income",
        "net_revenue",
    ]
    
    if "cagr_earnings_5y" in df.columns:
        display_cols.extend([
            "cagr_earnings_5y",
            "cagr_earnings_5y_final",
            "had_negative_earnings_5y",
        ])
    
    if "cagr_revenue_5y" in df.columns:
        display_cols.extend([
            "cagr_revenue_5y",
            "cagr_revenue_5y_final",
        ])
    
    display_cols = [c for c in display_cols if c in df.columns]
    display = df[display_cols].copy()
    display["reference_date"] = display["reference_date"].dt.date
    print(display.to_string(index=False))
    
    if args.output:
        with open(args.output, "w") as f:
            f.write(f"CAGR Report for {args.ticker}\n")
            f.write(f"Generated from {len(df)} quarters\n")
            f.write(f"Range: {df['reference_date'].min().date()} → {df['reference_date'].max().date()}\n\n")
            f.write(display.to_string(index=False))
        print(f"\nReport saved to: {args.output}")
    
    return 0


if __name__ == "__main__":
    exit(main())
