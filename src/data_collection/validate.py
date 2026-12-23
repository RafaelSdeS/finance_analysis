"""
validate.py — schema and sanity gate each collector runs before writing. Errors block the save,
warnings are logged. The cross-source check is tests/data_collection/validate_vs_yfinance.py.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PRICE_COLS = ["ticker", "trade_date", "open", "high", "low", "close",
              "adj_open", "adj_high", "adj_low", "adj_close",
              "volume", "volume_adjusted", "traded_amount", "num_trades"]

FUND_COLS = ["ticker", "reference_date", "net_income", "equity", "net_revenue",
             "total_assets", "ebitda", "shares_outstanding", "market_cap"]

DIVIDEND_COLS = ["ticker", "ex_date", "payment_date", "type", "value_per_share", "adjusted"]

CORP_EVENT_COLS = ["ticker", "date", "type", "ratio_from", "ratio_to", "factor"]

# A larger single-day adj_close ratio is more likely an error than a real move.
MAX_PLAUSIBLE_DAILY_MOVE = 50


@dataclass
class ValidationResult:
    passed: bool = True
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def error(self, msg: str):
        self.errors.append(msg)
        self.passed = False

    def warn(self, msg: str):
        self.warnings.append(msg)


def _common(df: pd.DataFrame, date_col: str, required: list[str]) -> ValidationResult:
    r = ValidationResult()
    if df.empty:
        r.error("empty dataframe")
        return r
    missing = [c for c in required if c not in df.columns]
    if missing:
        r.error(f"missing columns: {missing}")
        return r
    future = df[df[date_col] > pd.Timestamp.now() + pd.Timedelta(days=2)]
    if not future.empty:
        r.error(f"{len(future)} rows with future {date_col}")
    # Duplicates are per ticker: in corporate_events, a single multi-ticker file, different
    # companies legitimately share a date.
    dup_subset = ["ticker", date_col] if "ticker" in df.columns else [date_col]
    dupes = df.duplicated(subset=dup_subset)
    if dupes.any():
        r.error(f"{dupes.sum()} duplicate {'/'.join(dup_subset)} values present")
    return r


def validate_prices(df: pd.DataFrame) -> ValidationResult:
    r = _common(df, "trade_date", PRICE_COLS)
    if not r.passed:
        return r
    # NaN has to be checked explicitly: every check below is a comparison, and NaN compares
    # False. adj_* NaN is allowed, since deep-history microcaps underflow the 2-decimal prices
    # (features.py flags those rows).
    raw_ohlc = ["open", "high", "low", "close"]
    nan_ohlc = df[raw_ohlc].isna().any(axis=1)
    if nan_ohlc.any():
        r.error(f"{nan_ohlc.sum()} rows with NaN in {raw_ohlc}")
    if (df["close"] <= 0).any():
        r.error(f"{(df['close'] <= 0).sum()} rows with close <= 0")
    if (df["volume"] < 0).any():
        r.error("negative volume present")
    for open_c, high_c, low_c, close_c in (
        ("open", "high", "low", "close"),
        ("adj_open", "adj_high", "adj_low", "adj_close"),
    ):
        non_positive = (df[[open_c, high_c, low_c, close_c]] <= 0).any(axis=1)
        if non_positive.any():
            r.error(f"{non_positive.sum()} rows with non-positive {open_c}/{high_c}/{low_c}/{close_c}")
        bad_hl = df[high_c] < df[low_c]
        if bad_hl.any():
            r.error(f"{bad_hl.sum()} rows with {high_c} < {low_c}")
        eps = 1e-6  # float noise
        bracket_violation = (
            (df[open_c] < df[low_c] - eps) | (df[open_c] > df[high_c] + eps)
            | (df[close_c] < df[low_c] - eps) | (df[close_c] > df[high_c] + eps)
        )
        if bracket_violation.any():
            r.error(f"{bracket_violation.sum()} rows with {open_c}/{close_c} outside [{low_c}, {high_c}]")
    # may be holidays or halts, so only a warning
    gaps = df.sort_values("trade_date")["trade_date"].diff().dt.days
    if (gaps > 5).sum() > 0:
        r.warn(f"{(gaps > 5).sum()} gaps > 5 days (holidays/halts?)")
    # Probably an unrepaired split or a scale error, but a real large reverse split can happen,
    # so only a warning.
    adj_close = df.sort_values("trade_date")["adj_close"]
    ratio = (adj_close / adj_close.shift()).abs()
    extreme = ratio[(ratio > MAX_PLAUSIBLE_DAILY_MOVE) | (ratio < 1 / MAX_PLAUSIBLE_DAILY_MOVE)]
    if len(extreme):
        r.warn(f"{len(extreme)} day(s) with adj_close moving >{MAX_PLAUSIBLE_DAILY_MOVE}x "
               f"day-over-day (possible unrepaired split or scale/decimal error)")
    return r


def validate_fundamentals(df: pd.DataFrame) -> ValidationResult:
    r = _common(df, "reference_date", FUND_COLS)
    if not r.passed:
        return r
    # Nulls are normal early on (5y of history needed) and after a negative base year; only a
    # high rate later suggests a data problem.
    if "cagr_earnings_5y" in df.columns:
        late = df.sort_values("reference_date").iloc[20:]
        if len(late):
            null_rate = late["cagr_earnings_5y"].isna().mean()
            if null_rate > 0.5:
                r.warn(f"cagr_earnings_5y null rate {null_rate:.0%} after q20 (negative-base years, or data issue)")
    return r


def validate_us_fundamentals(df: pd.DataFrame) -> ValidationResult:
    """Gate for SEC fundamentals (keyed on `end`, no `ticker` column). Row anomalies only warn:
    each run rebuilds a company's whole history, so blocking the write over one bad row would
    lose far more than it protects."""
    r = ValidationResult()
    if df.empty:
        r.error("empty dataframe")
        return r
    numeric = df.select_dtypes(include="number")
    if not numeric.empty and np.isinf(numeric.to_numpy(dtype="float64", na_value=0.0)).any():
        r.warn("Inf value(s) present")
    if "total_assets" in df.columns and (df["total_assets"] < 0).any():
        r.warn(f"{(df['total_assets'] < 0).sum()} row(s) with negative total_assets (accounting-impossible)")
    if "shares_outstanding" in df.columns and (df["shares_outstanding"] < 0).any():
        r.warn(f"{(df['shares_outstanding'] < 0).sum()} row(s) with negative shares_outstanding")
    if "shares_outstanding_rejected_outlier" in df.columns and df["shares_outstanding_rejected_outlier"].any():
        n = int(df["shares_outstanding_rejected_outlier"].sum())
        r.warn(f"{n} row(s) had an implausible shares_outstanding value rejected "
               f"(companyfacts.reject_sequential_outliers) -- now NaN, not a guessed value")
    if "end" in df.columns and df["end"].duplicated().any():
        r.warn(f"{df['end'].duplicated().sum()} duplicate 'end' period(s)")

    # Accounting identities hold in any unit, so a violation means a wrong row or inconsistent
    # scaling between items.
    def _identity_warn(mask, label):
        if mask.any():
            r.warn(f"{int(mask.sum())} row(s) with {label}")

    cols = df.columns
    if {"equity", "total_assets"} <= set(cols):
        _identity_warn(df["equity"] > df["total_assets"], "equity > total_assets")
    if {"cash", "total_assets"} <= set(cols):
        _identity_warn(df["cash"] > df["total_assets"], "cash > total_assets")
    if {"current_assets", "total_assets"} <= set(cols):
        _identity_warn(df["current_assets"] > df["total_assets"], "current_assets > total_assets")

    if "period_months" in cols:
        bad = ~df["period_months"].isin([3, 6, 9, 12]) & df["period_months"].notna()
        if bad.any():
            r.warn(f"{int(bad.sum())} row(s) with a period_months value outside {{3,6,9,12}}")
        n_missing = df["period_months"].isna().sum()
        if n_missing:
            r.warn(f"{int(n_missing)} row(s) missing period_months")
        mixed = set(df["period_months"].dropna().unique())
        if {3, 12} <= mixed:
            n3 = int((df["period_months"] == 3).sum())
            n12 = int((df["period_months"] == 12).sum())
            r.warn(f"mixes quarterly and annual periods in the same file "
                   f"({n3} row(s) at period_months=3, {n12} at =12)")
    if "net_revenue" in cols:
        neg = df["net_revenue"] < 0
        if neg.any():
            r.warn(f"{int(neg.sum())} row(s) with negative net_revenue")
    if "flows_defined" in cols:
        n_undefined = int((df["flows_defined"] == 0).sum())
        if n_undefined:
            r.warn(f"{n_undefined} row(s) with flows_defined=0 "
                   f"(YTD reconstruction was unsafe -- flows NaN'd, not guessed)")
    return r


def validate_company_info(df: pd.DataFrame) -> ValidationResult:
    r = ValidationResult()
    if df.empty:
        r.error("empty dataframe")
        return r
    required = ["ticker", "ticker_primary", "corporate_name", "cvm_code", "cnpj"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        r.error(f"missing columns: {missing}")
        return r
    if df["ticker"].duplicated().any():
        r.error(f"{df['ticker'].duplicated().sum()} duplicate tickers")
    return r


def validate_macro(df: pd.DataFrame, name: str) -> ValidationResult:
    r = _common(df, "reference_date", ["reference_date", name])
    if not r.passed:
        return r
    if df[name].isna().all():
        r.error("all values null")
    return r


def validate_dividends(df: pd.DataFrame) -> ValidationResult:
    r = _common(df, "ex_date", DIVIDEND_COLS)
    if not r.passed:
        return r
    if (df["value_per_share"] <= 0).any():
        r.error(f"{(df['value_per_share'] <= 0).sum()} rows with value_per_share <= 0")
    return r


def validate_corporate_events(df: pd.DataFrame) -> ValidationResult:
    r = _common(df, "date", CORP_EVENT_COLS)
    if not r.passed:
        return r
    if (df["factor"] <= 0).any():
        r.error(f"{(df['factor'] <= 0).sum()} rows with factor <= 0")
    return r


def validate_sectors(df: pd.DataFrame) -> ValidationResult:
    r = ValidationResult()
    if df.empty:
        r.error("empty dataframe")
        return r
    missing = [c for c in ("name", "count") if c not in df.columns]
    if missing:
        r.error(f"missing columns: {missing}")
    return r
