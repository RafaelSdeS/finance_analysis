"""cross_sectional.py — sector/market-relative features (Pass 2 of
compute_features_chunked). Unlike features.py, these need the full universe
on the same date at once, so they can't run on a ticker-batch in isolation.
"""

import numpy as np
import pandas as pd

# float32 (~7 digits) is far more precision than any z-score, percentile or beta here
# carries, and this stage holds the whole universe at once: at US scale the 12 output
# columns cost 0.74GB instead of 1.47GB, and Pass 3 keeps them resident throughout.
OUT_DTYPE = "float32"

# Inputs compute_cross_sectional_features() needs, and the columns it adds —
# used to slim the frame down before holding the full universe in memory.
CROSS_SECTIONAL_INPUT_COLS = [
    "ticker", "trade_date", "sector", "pl", "pvp", "roe", "debt_equity",
    "div_yield_12m", "return_1m", "return_3m", "return_12m", "log_return",
]
CROSS_SECTIONAL_OUTPUT_COLS = [
    "pl_zscore_sector", "pvp_zscore_sector", "roe_zscore_sector", "debt_equity_zscore_sector",
    "div_yield_sector_percentile",
    "momentum_vs_market_1m", "momentum_vs_market_3m", "momentum_vs_market_12m",
    "momentum_vs_sector_1m", "momentum_vs_sector_3m", "momentum_vs_sector_12m",
    "beta_1y",
]

# Columns needed from the benchmark (BOVA11) series, which the build runs through the same
# compute_price_features() as every other ticker.
BENCHMARK_COLS = ["trade_date", "log_return", "return_1m", "return_3m", "return_12m"]

# Trading days (~1 year). min_periods is below the full window so beta isn't NaN for a
# ticker's whole first year, but high enough that the covariance estimate is stable.
BETA_WINDOW = 252
BETA_MIN_PERIODS = 60


def compute_cross_sectional_features(df, benchmark):
    """Sector/market-relative features: this stock against its sector peers and against the
    market on the same date. Must see the full universe in one call -- per ticker-batch it
    would compare each stock to whichever tickers shared its batch.

    `benchmark`: BOVA11's own price features (BENCHMARK_COLS), the market series for beta_1y
    and momentum_vs_market_*. A mean over the panel would instead define "the market" as the
    companies that survived into it. BOVA11 is never a row of the output.
    """

    print()
    print("=" * 80)
    print("COMPUTING CROSS-SECTIONAL (MARKET/SECTOR) FEATURES")
    print("=" * 80)

    # --- MEMORY SHAPE ---
    # The whole universe is in memory here, so frame width is a hard constraint. At US scale
    # (15M rows) the object columns `sector` (1.07GB) and `ticker` (0.80GB) outweigh
    # everything else, hence:
    #   1. both are cast to category: ~0.05GB, and the groupbys hash ints.
    #   2. results go into a separate narrow frame, `out`, built in the order
    #      ["ticker", "trade_date"] + CROSS_SECTIONAL_OUTPUT_COLS so the caller needs no
    #      re-selection (which would hold two copies). Keep the assignments in that order.
    df["ticker"] = df["ticker"].astype("category")
    df["sector"] = df["sector"].astype("category")

    out = pd.DataFrame(index=df.index)

    # Rows with a NaN sector are dropped by the groupby and stay NaN. observed=True: a
    # categorical grouper would otherwise build a group for every (date, sector) combination.
    sector_grp = df.groupby(["trade_date", "sector"], sort=False, observed=True)
    for col in ["pl", "pvp", "roe", "debt_equity"]:
        if col in df.columns:
            mean = sector_grp[col].transform("mean")
            std = sector_grp[col].transform("std")
            # std <= 0 or NaN (single-stock sectors) -> NaN
            out[f"{col}_zscore_sector"] = ((df[col] - mean) / std.where(std > 0)).astype(OUT_DTYPE)
            del mean, std

    # Sector-of-one guard: with a single member, a stock's "vs sector" metric
    # trivially collapses to itself (mean = own value, rank = 100th pct) —
    # NaN it out rather than silently reporting "in line with sector".
    sector_size = sector_grp["ticker"].transform("size")

    # Dividend yield percentile: percentile rank within sector per date
    out["div_yield_sector_percentile"] = sector_grp["div_yield_12m"].rank(
        pct=True
    ).where(sector_size > 1).astype(OUT_DTYPE)

    # --- MOMENTUM DECOMPOSITION (stock vs sector vs market) ---

    # BOVA11's own return on the same date. Exact date match, not asof: both trade on B3, so
    # a day BOVA11 didn't trade is NaN rather than a stale value.
    # .map(), not .merge(): a merge would build a second copy of the whole-universe frame.
    # It needs a unique index, hence drop_duplicates.
    bench = benchmark[BENCHMARK_COLS].drop_duplicates("trade_date").set_index("trade_date")

    for horizon in ("1m", "3m", "12m"):
        mkt = df["trade_date"].map(bench[f"return_{horizon}"])
        out[f"momentum_vs_market_{horizon}"] = (df[f"return_{horizon}"] - mkt).astype(OUT_DTYPE)
        del mkt

    # Sector mean per date, reusing sector_grp: rebuilding the groupby per horizon would
    # re-factorize the group keys over the whole universe.
    for horizon in ("1m", "3m", "12m"):
        out[f"momentum_vs_sector_{horizon}"] = (
            df[f"return_{horizon}"] - sector_grp[f"return_{horizon}"].transform("mean")
        ).where(sector_size > 1).astype(OUT_DTYPE)

    del sector_grp, sector_size

    # --- ROLLING BETA VS MARKET ---

    # Rolled per ticker over time, on a 3-column projection because each `g` copies every
    # column it carries. Results are written by position into one preallocated array: a list
    # of per-ticker Series plus a final concat would hold about three copies at once.
    beta_input = df[["ticker", "trade_date", "log_return"]].copy()
    beta_input["_mkt_log_return"] = df["trade_date"].map(bench["log_return"])
    beta = np.full(len(df), np.nan, dtype=OUT_DTYPE)
    for _, g in beta_input.groupby("ticker", sort=False, observed=True):
        g = g.sort_values("trade_date")
        cov = g["log_return"].rolling(BETA_WINDOW, min_periods=BETA_MIN_PERIODS).cov(g["_mkt_log_return"])
        var = g["_mkt_log_return"].rolling(BETA_WINDOW, min_periods=BETA_MIN_PERIODS).var()
        # row labels are preserved and unique, so this maps the group back to df positions
        beta[df.index.get_indexer(g.index)] = (cov / var).to_numpy()
    del beta_input
    out["beta_1y"] = beta
    del beta

    # ticker goes back to object: it is Pass 3's join key against an object column, and a
    # categorical key on one side of a join can silently match nothing.
    out.insert(0, "trade_date", df["trade_date"])
    out.insert(0, "ticker", df["ticker"].astype(object))

    print(f"Cross-sectional features computed for {len(out)} rows")
    return out
