"""features.py — per-ticker feature engineering (Pass 1 of compute_features_chunked).

Everything here works on one ticker's rows at a time, so it is safe on a ticker-batch.
cross_sectional.py holds what needs the full universe at once.
"""

import numpy as np
import pandas as pd

from .cagr_handler import fill_cagr_columns


# =============================================================================
# FILL MISSING CAGR VALUES
# =============================================================================

def fill_missing_cagr(fundamentals, anchor_month=12):
    """anchor_month: see cagr_handler.fill_cagr_columns. 12 for BR (CVM mandates a December
    fiscal year end); build_us_dataset.py passes None."""

    print()
    print("=" * 80)
    print("FILLING MISSING CAGR VALUES")
    print("=" * 80)

    fundamentals_by_ticker = dict(tuple(fundamentals.groupby("ticker", sort=False)))
    dfs = []
    for ticker in sorted(fundamentals["ticker"].unique()):
        ticker_df = fundamentals_by_ticker[ticker].copy()

        earnings_before = ticker_df["cagr_earnings_5y"].isna().sum() if "cagr_earnings_5y" in ticker_df.columns else 0
        revenue_before = ticker_df["cagr_revenue_5y"].isna().sum() if "cagr_revenue_5y" in ticker_df.columns else 0

        ticker_df = fill_cagr_columns(ticker_df, anchor_month=anchor_month)

        earnings_after = ticker_df["cagr_earnings_5y_final"].isna().sum()
        revenue_after = ticker_df["cagr_revenue_5y_final"].isna().sum()

        dfs.append(ticker_df)

        print(f"{ticker}: earnings nulls {earnings_before} → {earnings_after}, revenue nulls {revenue_before} → {revenue_after}")

    fundamentals = pd.concat(dfs, ignore_index=True)
    fundamentals = fundamentals.sort_values(["ticker", "reference_date"])

    print(f"CAGR filling complete: {len(fundamentals)} total rows")

    return fundamentals


# =============================================================================
# COMPUTE DIVIDEND FEATURES
# =============================================================================

def compute_dividend_features(dataset, dividends):
    """Trailing-12-month dividend yield, count and nominal value per share."""

    print()
    print("=" * 80)
    print("COMPUTING DIVIDEND FEATURES")
    print("=" * 80)

    # 365 calendar days, not 252 rows: this is a date search over ex_date. A 252-day window
    # would miss ~113 days of dividends and read 0 for annual payers part of the year.
    window = np.timedelta64(365, "D")

    dividends_by_ticker = dict(tuple(dividends.groupby("ticker", sort=False)))

    result = []
    for ticker, g in dataset.groupby("ticker", sort=False):
        g = g.sort_values("trade_date").copy()

        div = dividends_by_ticker.get(ticker, dividends.iloc[0:0]).sort_values("ex_date")

        if len(div) == 0:
            g["div_yield_12m"] = 0.0
            g["div_count_12m"] = 0
            g["div_value_12m"] = 0.0
            result.append(g)
            continue

        # Yield per event at its own ex-date's raw close, which shares value_per_share's nominal
        # basis. adj_close is discounted by every later dividend and split, so dividing by it
        # would overstate old yields and mix pre- and post-split prices.
        px = g[["trade_date", "close"]].rename(columns={"trade_date": "ex_date"})
        div = pd.merge_asof(div, px, on="ex_date", direction="backward")
        with np.errstate(divide="ignore", invalid="ignore"):
            event_yield = np.where(div["close"] > 0, div["value_per_share"] / div["close"], 0.0)

        # Window (trade_date - 365d, trade_date]: searchsorted over sorted ex_dates gives the
        # count, cumulative sums give the totals.
        ex = div["ex_date"].to_numpy()
        cum_yield = np.concatenate([[0.0], np.cumsum(event_yield)])
        # Nominal trailing sum = annual dividend per share, for payout_ratio and
        # dividend_coverage_ratio. (div_value_recent is only the single latest payment.)
        cum_value = np.concatenate([[0.0], np.cumsum(div["value_per_share"].to_numpy())])
        td = g["trade_date"].to_numpy()

        hi = np.searchsorted(ex, td, side="right")           # ex_date <= trade_date
        lo = np.searchsorted(ex, td - window, side="right")  # ex_date <= trade_date - 365d
        count = hi - lo
        g["div_yield_12m"] = cum_yield[hi] - cum_yield[lo]
        g["div_count_12m"] = count
        g["div_value_12m"] = cum_value[hi] - cum_value[lo]

        result.append(g)

    print(f"Dividend features added for {len(result)} tickers")
    return pd.concat(result, ignore_index=True)


# =============================================================================
# PRICE FEATURES
# =============================================================================

# log_return compares adjacent ROWS. Across a real hole in the data (relisting under a recycled
# code, a vendor gap) that would report years of movement as one day's return. Illiquid
# microcaps legitimately go 47-53 days without trading, so the threshold sits well above that.
MAX_RETURN_GAP_DAYS = 120


def _rsi(series, n=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(n).mean()
    loss  = (-delta.clip(upper=0)).rolling(n).mean()
    rsi = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    # With no down days RS divides by zero, but RSI is still defined: 100 if there was any
    # gain, 50 if the window was flat.
    zero_loss = loss == 0
    return rsi.where(~zero_loss, np.where(gain > 0, 100.0, 50.0))


def compute_price_features(df):

    print()
    print("=" * 80)
    print("COMPUTING PRICE FEATURES")
    print("=" * 80)

    result = []
    for ticker, g in df.groupby("ticker", sort=False):
        g = g.sort_values("trade_date")
        # Non-positive prices become NaN here, and every rolling feature below uses `adj`: a
        # vendor-rounded 0.00 would read as a -100% drawdown and contaminate later windows.
        adj = g["adj_close"].where(g["adj_close"] > 0)
        prev_adj_close = adj.shift(1)
        g["log_return"]     = np.log(adj / prev_adj_close)
        gap_days = g["trade_date"].diff().dt.days
        large_gap = gap_days > MAX_RETURN_GAP_DAYS
        g.loc[large_gap, "log_return"] = np.nan
        # BolsAI rounds adj_close to 2 decimals. In deep microcap history the true value falls
        # below that and is stored as 0.00 or stuck at e.g. 0.03, giving fake zero returns. The
        # precision is unrecoverable, so flag it. Requires exact 2-decimal quantization, since
        # some tickers (TIMS3) really are that low-priced with full precision.
        near_floor = (g["adj_close"] > 0) & (g["adj_close"] < 0.05)
        quantized = np.isclose(g["adj_close"], g["adj_close"].round(2))
        # isna() must be its own term: np.isclose(NaN, NaN) is False.
        g["adj_close_precision_degraded"] = (
            g["adj_close"].isna() | (g["adj_close"] <= 0) | (near_floor & quantized)
        ).astype(int)

        # overnight_gap + intraday_return == log_return. overnight_gap uses the prior close, so
        # it needs the same large-gap guard; intraday_return is within one day and doesn't.
        adj_open = g["adj_open"].where(g["adj_open"] > 0)
        g["overnight_gap"]    = np.log(adj_open / prev_adj_close)
        g["intraday_return"]  = np.log(adj / adj_open)
        g.loc[large_gap, "overnight_gap"] = np.nan

        g["volatility_20d"] = g["log_return"].rolling(20).std()
        g["volatility_60d"] = g["log_return"].rolling(60).std()
        # >1: volatility expanding; <1: contracting.
        g["volatility_ratio_20_60"] = g["volatility_20d"] / g["volatility_60d"]
        g["ma_20"]          = adj.rolling(20).mean()
        g["ma_60"]          = adj.rolling(60).mean()
        # Relative to its own trend: the raw MA level isn't comparable across tickers.
        g["price_vs_ma20"]  = adj / g["ma_20"]
        g["price_vs_ma60"]  = adj / g["ma_60"]
        # adj_high/adj_low: raw and adjusted prices are on different scales around splits.
        g["hl_ratio"]       = (g["adj_high"] - g["adj_low"]) / adj
        # True range also counts the distance from the prior close, which hl_ratio misses on
        # gap days. Same large-gap guard as overnight_gap.
        true_range = pd.concat([
            g["adj_high"] - g["adj_low"],
            (g["adj_high"] - prev_adj_close).abs(),
            (g["adj_low"] - prev_adj_close).abs(),
        ], axis=1).max(axis=1)
        g["true_range_ratio"] = true_range / adj
        g.loc[large_gap, "true_range_ratio"] = np.nan
        g["drawdown"]       = (adj - adj.cummax()) / adj.cummax()
        g["rsi_14"]         = _rsi(adj, 14)
        # Relative to its own average: share counts aren't comparable across tickers. Adjusted,
        # or a split would read as a volume spike for the next 20 days. Repeated reverse splits
        # round the vendor's adjusted count to 0 (PDGR3); traded currency has neither problem.
        vol = g["volume_adjusted"]
        if ((vol == 0) & (g["volume"] > 0)).any():
            vol = g["traded_amount"]
        g["volume_ratio_20d"] = vol / vol.rolling(20).mean()
        # Amihud illiquidity: price impact per unit of currency traded. traded_amount, not
        # volume*adj_close: the latter shrinks with every later dividend, which would inflate
        # the measure further back in time. Traded currency is invariant to splits.
        g["amihud_illiquidity"] = g["log_return"].abs() / g["traded_amount"]
        g["return_1m"]      = g["log_return"].rolling(21).sum()
        g["return_3m"]      = g["log_return"].rolling(63).sum()
        g["return_6m"]      = g["log_return"].rolling(126).sum()
        g["return_12m"]     = g["log_return"].rolling(252).sum()
        result.append(g)

    print(f"Price features added for {len(result)} tickers")
    return pd.concat(result, ignore_index=True)


# =============================================================================
# FUNDAMENTAL FEATURES
# =============================================================================

# pct_change(4)/diff(1)/shift(4) below count ROWS, which only means quarters if none is
# missing. A skipped quarter stretches "4 quarters back" to 15+ months. Quarter-ends are 89-92
# days apart; these bounds accept that with margin and reject a gap.
QOQ_GAP_DAYS = (60, 120)     # ~1 real quarter apart
YOY_GAP_DAYS = (300, 400)    # ~4 real contiguous quarters (1 year) apart


def _within_calendar_gap(dates: pd.Series, lookback: int, lo_days: int, hi_days: int) -> pd.Series:
    """True where the row `lookback` rows back is also `lookback` quarters back in time."""
    gap = (dates - dates.shift(lookback)).dt.days
    return gap.between(lo_days, hi_days)


def compute_fundamental_features(df, margin_col="gross_margin"):
    """Runs on the fundamentals table BEFORE the asof merge.

    `margin_col` feeds f_margin_improving. build_us_dataset.py passes "net_margin", because US
    gross_margin is ~94% null (filers rarely tag COGS separately)."""

    print()
    print("=" * 80)
    print("COMPUTING FUNDAMENTAL FEATURES")
    print("=" * 80)

    result = []
    for ticker, g in df.groupby("ticker", sort=False):
        g = g.sort_values("reference_date")

        # earnings_yield is not here: it needs the daily re-anchored P/L, so
        # compute_advanced_features computes it. market_cap and ebitda are absent (not just
        # NaN) in the US corpus, hence the column guards.
        g["book_to_market"]        = g["equity"] / g["market_cap"] if "market_cap" in g.columns else np.nan
        g["cash_ratio"]            = g["cash"] / g["current_liabilities"]
        g["net_debt_to_assets"]    = g["net_debt"] / g["total_assets"]
        g["working_capital_ratio"] = (g["current_assets"] - g["current_liabilities"]) / g["total_assets"]

        # YoY growth (4 quarters back)
        yoy_ok = _within_calendar_gap(g["reference_date"], 4, *YOY_GAP_DAYS)
        g["revenue_growth_yoy"]       = g["net_revenue"].pct_change(4, fill_method=None).where(yoy_ok)
        g["earnings_growth_yoy"]      = g["net_income"].pct_change(4, fill_method=None).where(yoy_ok)
        g["ebitda_growth_yoy"]        = (
            g["ebitda"].pct_change(4, fill_method=None).where(yoy_ok) if "ebitda" in g.columns else np.nan
        )
        g["total_assets_growth_yoy"]  = g["total_assets"].pct_change(4, fill_method=None).where(yoy_ok)
        g["total_debt_growth_yoy"]    = g["total_debt"].pct_change(4, fill_method=None).where(yoy_ok)

        # 1-lag change. What it means depends on the input:
        #   debt_equity, current_ratio (point in time): a true adjacent-quarter change, `_qoq`.
        #   gross_margin, net_margin, roe (TTM numerator): the three shared quarters cancel, so
        #     this is the newest quarter vs. the same quarter a year ago, `_yoy_1q`.
        #   roa: same shape as roe, but keeps its historical `_qoq` name.
        # Complements the *_trend_4q (diff(4)) family: diff(1) turns first, diff(4) confirms.
        qoq_ok = _within_calendar_gap(g["reference_date"], 1, *QOQ_GAP_DAYS)
        g["gross_margin_yoy_1q"] = g["gross_margin"].diff(1).where(qoq_ok)
        g["net_margin_yoy_1q"]   = g["net_margin"].diff(1).where(qoq_ok)
        g["roe_yoy_1q"]         = g["roe"].diff(1).where(qoq_ok)
        g["roa_qoq"]           = g["roa"].diff(1).where(qoq_ok)
        g["debt_equity_qoq"]   = g["debt_equity"].diff(1).where(qoq_ok)
        g["current_ratio_qoq"] = g["current_ratio"].diff(1).where(qoq_ok)

        # Partial Piotroski F-score: 5 points, without the cash-flow components. A comparison
        # with a missing input is undefined, not False, or it would read as "declining".
        def _yoy_flag(s, op):
            prev = s.shift(4)
            return op(s, prev).where(yoy_ok & s.notna() & prev.notna()).astype(float)

        margin = g[margin_col] if margin_col in g.columns else pd.Series(np.nan, index=g.index)
        g["f_roa_positive"]        = (g["roa"] > 0).where(g["roa"].notna()).astype(float)
        g["f_roa_improving"]       = _yoy_flag(g["roa"], lambda a, b: a > b)
        g["f_margin_improving"]    = _yoy_flag(margin, lambda a, b: a > b)
        g["f_leverage_decreasing"] = _yoy_flag(g["debt_equity"], lambda a, b: a < b)
        g["f_liquidity_improving"] = _yoy_flag(g["current_ratio"], lambda a, b: a > b)
        f_cols = ["f_roa_positive", "f_roa_improving", "f_margin_improving",
                  "f_leverage_decreasing", "f_liquidity_improving"]
        # skipna=False: a score with an undefined component is itself undefined.
        g["f_score"] = g[f_cols].sum(axis=1, skipna=False)

        result.append(g)

    print(f"Fundamental features added for {len(result)} tickers")
    return pd.concat(result, ignore_index=True)


# =============================================================================
# MACRO FEATURES
# =============================================================================

def compute_macro_features(df):
    """Requires log_return (from compute_price_features) and selic/ipca already merged."""

    print()
    print("=" * 80)
    print("COMPUTING MACRO FEATURES")
    print("=" * 80)

    # selic is a DAILY rate in percent, ipca a MONTHLY one. Neither is annual.
    df["excess_return"]    = df["log_return"] - np.log1p(df["selic"] / 100)
    df["real_return"]      = df["log_return"] - np.log1p(df["ipca"] / 100) / 21

    # selic_trend_20d comes from merge_macro(), computed on the raw daily series. On a
    # ticker-blocked batch any 20-row shift would mix unrelated tickers and dates.

    return df


# =============================================================================
# DAILY VALUATION RE-ANCHORING
# =============================================================================

def rescale_price_linear_ratios(df, factor):
    """Rescale every price-linear ratio by `factor` (book_to_market inversely). Used for the
    daily re-anchor and for merge.py's close_price swap: both change the price those ratios
    were built on. Columns are guarded because US fundamentals carry no market_cap here.
    """
    if "market_cap" in df.columns and "net_debt" in df.columns:
        ev_api = df["market_cap"] + df["net_debt"]
        for col in ("ev_ebit", "ev_ebitda"):
            if col in df.columns:
                denom = ev_api / df[col].where(df[col].abs() > 1e-12)
                df[col] = (df["market_cap"] * factor + df["net_debt"]) / denom
    for col in ("pl", "pvp", "market_cap", "p_sr", "p_ebit", "p_ebitda", "p_assets"):
        if col in df.columns:
            df[col] = df[col] * factor
    if "book_to_market" in df.columns:
        df["book_to_market"] = df["book_to_market"] / factor
    return df


def recompute_valuation_daily(df):
    """Re-anchor valuation ratios from the filing-date close to each day's close.

    Fundamentals carry pl/pvp/market_cap at close_price, frozen until the next filing.
    Rescaling by close/close_price is exact for any ratio with price in the numerator.
    """

    print()
    print("=" * 80)
    print("RE-ANCHORING VALUATION RATIOS TO DAILY CLOSE")
    print("=" * 80)

    factor = (df["close"] / df["close_price"]).where(df["close_price"] > 0)

    # A 3x jump within a day of the filing is almost certainly an unrecorded split. Lower
    # thresholds flag ordinary bull markets.
    near_filing = (df["trade_date"] - df["fundamentals_available_date"]).dt.days.between(0, 1)
    suspicious = near_filing & ((factor > 3.0) | (factor < 1 / 3.0))
    if suspicious.any():
        bad = sorted(df.loc[suspicious, "ticker"].unique())
        print(f"WARNING: close/close_price jump >200% within 1 day of filing date "
              f"for {len(bad)} tickers (likely unrecorded split): {bad[:20]}")

    df = rescale_price_linear_ratios(df, factor)

    # Lets a model tell "no filing yet" from an average company after NaN imputation.
    df["has_fundamentals"] = df["reference_date"].notna().astype(float)

    # close_price is redundant now. fundamentals_available_date stays: validation needs it.
    df = df.drop(columns=["close_price"])

    print(f"Valuation ratios re-anchored for {len(df)} rows")
    return df


# =============================================================================
# ADVANCED CONTEXTUAL FEATURES (for conservative long-term allocation)
# =============================================================================

# "Enough history to not be noise" for the rolling percentiles (~1 quarter), same convention
# as cross_sectional.BETA_MIN_PERIODS.
PERCENTILE_MIN_PERIODS = 60


def _safe_ratio(numerator, denominator, min_abs=1e-6):
    """numerator / denominator, NaN where |denominator| is near zero. Not `x / (y + 1e-8)`: that
    yields huge finite values, which clean_dataset's inf->NaN pass can't catch."""
    return numerator / denominator.where(denominator.abs() > min_abs)


def _add_statement_ratios(df):
    """Payout, earnings quality, turnover and filing age, from the latest filing on each row."""
    # div_value_12m is the trailing-12-month sum. lpa is EPS.
    df["payout_ratio"] = _safe_ratio(df["div_value_12m"], df["lpa"])

    # Can EBITDA cover the trailing-12m dividend? Paying nothing is common, so the guard is
    # > 0 rather than _safe_ratio's near-zero test.
    annual_dividend = df["div_value_12m"] * df["shares_outstanding"]
    # ebitda is absent from the US corpus.
    df["dividend_coverage_ratio"] = (
        df["ebitda"] / annual_dividend.where(annual_dividend > 0) if "ebitda" in df.columns else np.nan
    )

    df["revenue_per_earning"] = _safe_ratio(df["net_revenue"], df["net_income"])

    df["revenue_vs_earnings_growth_delta"] = (
        df["revenue_growth_yoy"] - df["earnings_growth_yoy"]
    )

    # *100: every other margin in the dataset is a percent.
    df["ebitda_margin"] = (
        _safe_ratio(df["ebitda"], df["net_revenue"]) * 100 if "ebitda" in df.columns else np.nan
    )

    # Share of the float traded today, comparable across company sizes. (volume_ratio_20d
    # only compares a ticker with its own recent norm.)
    df["turnover_ratio"] = df["volume"] / df["shares_outstanding"]

    # Counted from when the market saw the numbers, not from the quarter they describe.
    df["days_since_fundamental"] = (df["trade_date"] - df["fundamentals_available_date"]).dt.days


def _add_history_percentiles(df):
    """Where today's volatility/price/P/L/drawdown ranks in the ticker's own past. Re-sorts df."""
    # ponytail: sort once in place and use groupby().transform; building per-ticker copies and
    # concatenating them held two extra copies of the batch.
    df.sort_values(["ticker", "trade_date"], inplace=True, ignore_index=True)
    by_ticker = df["ticker"]

    # rolling.rank(method="max", pct=True) = share of window values <= the current one.
    window_252 = 252 * 5  # 5 years

    def _rolling_pct(s, window):
        return s.groupby(by_ticker, sort=False).transform(
            lambda x: x.rolling(window, min_periods=PERCENTILE_MIN_PERIODS).rank(
                method="max", pct=True
            )
        )

    # Rolling, so row i only sees rows <= i: a plain .rank() would use the ticker's future.
    # min_periods, because a rank within 1-3 rows is trivially 100%.
    df["volatility_20d_percentile"] = _rolling_pct(df["volatility_20d"], window_252)
    df["volatility_60d_percentile"] = _rolling_pct(df["volatility_60d"], window_252)

    # Masked like in compute_price_features, or a 0.00 row becomes the window minimum.
    adj = df["adj_close"].where(df["adj_close"] > 0)
    df["price_percentile_5y"] = _rolling_pct(adj, window_252)

    # 1-year version: the usual "52-week high/low".
    df["price_percentile_1y"] = _rolling_pct(adj, 252)
    del adj

    df["pl_percentile_5y"] = _rolling_pct(df["pl"], window_252)

    df["drawdown_percentile"] = _rolling_pct(df["drawdown"], 252)


def _add_quarterly_trends(df):
    """4-quarter change per fundamental, plus the count of quarters filed so far. Re-sorts df."""
    # diff(4) must cover 4 fiscal quarters, not 4 daily rows of a forward-filled value: keep one
    # row per (ticker, reference_date), diff there, then map back to every day.
    df.sort_values(["ticker", "reference_date"], inplace=True, ignore_index=True)

    # One diff(4) for each metric with a 1-lag change above. The first three keep their
    # historical, inconsistent names because downstream code references them.
    trend_cols = {
        "roe": "roe_trend_4q",
        "net_margin": "margin_trend_4q",
        "debt_equity": "debt_trend_4q",
        "roa": "roa_trend_4q",
        "gross_margin": "gross_margin_trend_4q",
        "current_ratio": "current_ratio_trend_4q",
    }
    # ponytail: build only the new columns per ticker and assign them index-aligned.
    parts = []
    for _, g in df.groupby("ticker", sort=False):
        q = g.drop_duplicates("reference_date").set_index("reference_date").sort_index()
        part = pd.DataFrame(index=g.index)
        for col, out in trend_cols.items():
            # the column can be absent altogether (US gross_margin)
            part[out] = g["reference_date"].map(q[col].diff(4)) if col in q.columns else np.nan

        # Distinct quarters filed so far: explains every window-based NaN (CAGR, YoY, trends).
        # NaN on rows without fundamentals.
        q["n_quarters_cumulative"] = range(1, len(q) + 1)
        part["n_quarters_available"] = g["reference_date"].map(q["n_quarters_cumulative"])

        parts.append(part)

    trends = pd.concat(parts)
    del parts
    for col in trends.columns:
        df[col] = trends[col]
    del trends


def _add_relative_valuation(df):
    """PEG, P/VP over ROE, earnings yield vs. SELIC, and CAGR-defined flags."""
    # PEG: P/L over earnings growth in percent
    df["peg_ratio"] = _safe_ratio(df["pl"], df["earnings_growth_yoy"] * 100)

    # low P/VP with high ROE = cheap quality
    df["pvp_to_roe_ratio"] = _safe_ratio(df["pvp"], df["roe"])

    # selic is a daily rate; annualize it before comparing with the annual earnings yield.
    df["earnings_yield"] = _safe_ratio(1.0, df["pl"])
    selic_annualized = (1 + df["selic"] / 100) ** 252 - 1
    df["earnings_yield_vs_selic"] = df["earnings_yield"] - selic_annualized

    # fill_missing_cagr creates the *_final columns; test fixtures may omit them
    if "cagr_earnings_5y_final" in df.columns:
        df["cagr_earnings_defined"] = df["cagr_earnings_5y_final"].notna().astype(float)
    if "cagr_revenue_5y_final" in df.columns:
        df["cagr_revenue_defined"] = df["cagr_revenue_5y_final"].notna().astype(float)


def compute_advanced_features(df):
    """Context-aware raw metrics, no thresholds. Mutates df in place; the order below fixes
    the output column order and the final (ticker, reference_date) row order."""
    print()
    print("=" * 80)
    print("COMPUTING ADVANCED CONTEXTUAL FEATURES")
    print("=" * 80)

    _add_statement_ratios(df)
    _add_history_percentiles(df)
    _add_quarterly_trends(df)
    _add_relative_valuation(df)

    print(f"Advanced features computed for {len(df)} rows")
    return df


# =============================================================================
# HISTORY-RELATIVE (PER-TICKER OWN-HISTORY) FEATURES
# =============================================================================

# How unusual a value is for THIS company, against its own trailing history (cross_sectional.py
# compares with peers, the RobustScaler with the whole panel). A trailing rolling statistic,
# not a fitted transform, so it doesn't depend on the train/test split.
FUND_ZHIST_COLS = [
    "pl", "pvp", "roe", "net_margin", "ebitda_margin", "debt_equity",
    "net_debt_ebitda", "earnings_yield", "book_to_market", "current_ratio",
    "asset_turnover",
]
FUND_ZHIST_WINDOW_QUARTERS = 20   # 5y of quarterly filings
FUND_ZHIST_MIN_QUARTERS = 8       # below this a per-ticker median/IQR is too noisy -> NaN

DAILY_ZHIST_COLS = ["amihud_illiquidity", "turnover_ratio"]
DAILY_ZHIST_WINDOW_DAYS = 1260    # 5y of trading days
DAILY_ZHIST_MIN_DAYS = 252        # 1y warm-up


def _rolling_robust_zscore(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    """(x - rolling median) / rolling IQR over a trailing window that includes the current row.
    NaN when the window is constant (IQR == 0)."""
    roll = s.rolling(window=window, min_periods=min_periods)
    median = roll.median()
    iqr = roll.quantile(0.75) - roll.quantile(0.25)
    z = (s - median) / iqr
    return z.where(iqr != 0)


def compute_history_relative_features(df):
    """Per-ticker z-scores against the company's own history (`*_zhist_5y`).

    Fundamentals are quarterly values repeated over ~63 daily rows, so they are rolled over one
    row per (ticker, reference_date) and mapped back. Daily columns roll directly.

    Must run after compute_advanced_features, which creates several of the inputs.
    """

    print()
    print("=" * 80)
    print("COMPUTING HISTORY-RELATIVE (PER-TICKER) FEATURES")
    print("=" * 80)

    fund_cols = [c for c in FUND_ZHIST_COLS if c in df.columns]
    daily_cols = [c for c in DAILY_ZHIST_COLS if c in df.columns]

    # ponytail: sort once in place and build only the new columns, as in _add_quarterly_trends.
    df.sort_values(["ticker", "trade_date"], inplace=True, ignore_index=True)

    parts = []
    for _, g in df.groupby("ticker", sort=False):
        part = pd.DataFrame(index=g.index)

        for col in daily_cols:
            part[f"{col}_zhist_5y"] = _rolling_robust_zscore(
                g[col], DAILY_ZHIST_WINDOW_DAYS, DAILY_ZHIST_MIN_DAYS
            )

        q = g.drop_duplicates("reference_date").set_index("reference_date").sort_index()
        for col in fund_cols:
            q_zhist = _rolling_robust_zscore(q[col], FUND_ZHIST_WINDOW_QUARTERS, FUND_ZHIST_MIN_QUARTERS)
            part[f"{col}_zhist_5y"] = g["reference_date"].map(q_zhist)

        parts.append(part)

    zhist = pd.concat(parts)
    del parts
    for col in zhist.columns:
        df[col] = zhist[col]
    del zhist
    print(f"History-relative features added for {df['ticker'].nunique()} tickers")
    return df
