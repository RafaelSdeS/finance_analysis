#!/usr/bin/env python3
"""
Per-ticker feature engineering: price technicals, fundamental ratios,
valuation re-anchoring, and the "advanced" contextual features.

Validates that feature formulas (RSI, MAs, volatility, drawdown, returns,
etc.) compute correct values from synthetic price data. Mirrors
src/build_dataset/features.py.
"""


import numpy as np
import pandas as pd

from src.build_dataset.features import (
    compute_price_features,
    compute_fundamental_features,
    compute_advanced_features,
    compute_dividend_features,
    recompute_valuation_daily,
)


def approx(a: float, b: float, tol: float = 1e-6) -> bool:
    """Approximate equality allowing for floating-point rounding."""
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    return abs(a - b) < tol


def test_log_return_basic() -> None:
    """Log returns: [100, 102, 101] → [NaN, log(1.02), log(101/102)]."""
    df = pd.DataFrame({
        "ticker": ["A"] * 3,
        "trade_date": pd.date_range("2026-01-01", periods=3),
        "adj_close": [100.0, 102.0, 101.0],
        "adj_high": [100.0, 102.0, 101.0],
        "adj_low": [100.0, 102.0, 101.0],
        "adj_open": [100.0, 102.0, 101.0],
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    assert pd.isna(result.iloc[0]["log_return"]), "first row: no prior price"
    assert approx(result.iloc[1]["log_return"], np.log(102.0 / 100.0), tol=1e-9)
    assert approx(result.iloc[2]["log_return"], np.log(101.0 / 102.0), tol=1e-9)


def test_log_return_nan_across_large_calendar_gap() -> None:
    """log_return must be NaN across a raw-data gap wider than
    MAX_RETURN_GAP_DAYS -- otherwise a multi-year collection hole (e.g. a
    ticker delisted then relisted under a recycled code, or an unfillable
    vendor gap) reads as a fake single-day return spanning years (confirmed:
    VBBR3/BRDT3 -95.6% across a 14.9-year hole). A normal weekend/holiday gap
    (well under the threshold) must be computed as usual."""
    from src.build_dataset.features import MAX_RETURN_GAP_DAYS

    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03",
                            "2025-06-01", "2025-06-02"])  # ~5.4-year gap after row 2
    df = pd.DataFrame({
        "ticker": ["A"] * 5,
        "trade_date": dates,
        "adj_close": [10.0, 10.5, 11.0, 50.0, 51.0],
        "adj_high": [10.0, 10.5, 11.0, 50.0, 51.0],
        "adj_low": [10.0, 10.5, 11.0, 50.0, 51.0],
        "adj_open": [10.0, 10.5, 11.0, 50.0, 51.0],
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    assert pd.isna(result.iloc[0]["log_return"])  # no prior row
    assert approx(result.iloc[1]["log_return"], np.log(10.5 / 10.0))  # normal 1-day gap
    assert approx(result.iloc[2]["log_return"], np.log(11.0 / 10.5))
    assert pd.isna(result.iloc[3]["log_return"]), "gap far exceeding MAX_RETURN_GAP_DAYS must be NaN"
    assert approx(result.iloc[4]["log_return"], np.log(51.0 / 50.0))  # normal again after the gap
    assert MAX_RETURN_GAP_DAYS < (dates[3] - dates[2]).days


def test_nonpositive_adjclose_masks_all_price_technicals() -> None:
    """A 2-decimal vendor-precision-floor adj_close of exactly 0.00 mid-series
    (BIOM3/LUXM4/NUTR3/UNIP6 in the real dataset, 2026-07-24 audit) must NaN
    out every technical derived from adj_close on that row -- not silently
    rank/average a literal 0 in as a real price. Previously only the
    log-return path was masked; ma_20/60, drawdown, rsi_14, hl_ratio,
    true_range_ratio, and price_vs_ma20/60 all read raw adj_close and
    produced a fake -100% drawdown, ma dragged toward 0, and rsi_14 -> 0."""
    n = 30
    prices = [5.0] * n
    prices[25] = 0.0  # precision-floor underflow row

    df = pd.DataFrame({
        "ticker": ["A"] * n,
        "trade_date": pd.date_range("2026-01-01", periods=n),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)
    zero_row = result.iloc[25]

    for col in ("hl_ratio", "true_range_ratio", "drawdown", "rsi_14",
                "price_vs_ma20", "ma_20"):
        assert pd.isna(zero_row[col]), f"{col} should be NaN on the masked (adj_close<=0) row"

    # ma_20 must never be dragged toward the precision-floor zero on any row
    assert (result["ma_20"].dropna() > 0).all(), "ma_20 polluted by a masked zero"
    # drawdown must never read a fake -100% off the masked zero
    assert (result["drawdown"].dropna() > -0.99).all(), "drawdown polluted by a masked zero"
    # cummax used for drawdown skips the masked NaN, so the row right after
    # recovers cleanly (constant-price series -> drawdown back to 0)
    assert approx(result.iloc[26]["drawdown"], 0.0)


def test_moving_averages() -> None:
    """MA20/60: rolling mean of prices. First 19/59 rows should be NaN."""
    prices = [100.0 + i * 0.5 for i in range(100)]  # Linear increase
    df = pd.DataFrame({
        "ticker": ["A"] * 100,
        "trade_date": pd.date_range("2026-01-01", periods=100),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # First 19 rows (indices 0-18) should have NaN ma_20
    for i in range(19):
        assert pd.isna(result.iloc[i]["ma_20"]), f"row {i}: ma_20 should be NaN"

    # Row 19 (index 19) is first non-NaN: mean of indices 0-19 (20 values)
    expected_ma20_at_19 = np.mean(prices[0:20])
    assert approx(result.iloc[19]["ma_20"], expected_ma20_at_19, tol=1e-6)

    # Similarly for MA60: first 59 should be NaN
    for i in range(59):
        assert pd.isna(result.iloc[i]["ma_60"]), f"row {i}: ma_60 should be NaN"

    # Row 59 is first non-NaN MA60: mean of indices 0-59 (60 values)
    expected_ma60_at_59 = np.mean(prices[0:60])
    assert approx(result.iloc[59]["ma_60"], expected_ma60_at_59, tol=1e-6)


def test_volatility() -> None:
    """Volatility: std dev of log returns over window. Zero std when prices constant."""
    # Constant prices → zero returns → zero volatility
    df = pd.DataFrame({
        "ticker": ["A"] * 30,
        "trade_date": pd.date_range("2026-01-01", periods=30),
        "adj_close": [100.0] * 30,
        "adj_high": [100.0] * 30,
        "adj_low": [100.0] * 30,
        "adj_open": [100.0] * 30,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # After the first 20 returns (at index 20+), volatility_20d should be ~0
    assert result.iloc[25]["volatility_20d"] < 1e-10, "constant prices should give ~0 volatility"


def test_rsi_calculation() -> None:
    """RSI formula: 100 - (100 / (1 + avg_gain / avg_loss))."""
    # Simple test: alternating up/down → balanced RSI
    prices = [100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 100.0] * 2
    df = pd.DataFrame({
        "ticker": ["A"] * len(prices),
        "trade_date": pd.date_range("2026-01-01", periods=len(prices)),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # After 14 periods, RSI with balanced gains/losses should be ~50
    rsi_14 = result.iloc[15]["rsi_14"]
    assert not pd.isna(rsi_14), "RSI should not be NaN at row 15"
    # Balanced up/down → RS = 1 → RSI = 100 - 100/2 = 50
    assert 40 < rsi_14 < 60, f"balanced alternating should give RSI ~50, got {rsi_14:.1f}"


def test_rsi_mixed_trend() -> None:
    """Mixed trend with both gains and losses → RSI should be valid (not NaN)."""
    # Create series with alternating ups and downs: +3%, -1%, +3%, -1%, ...
    prices = []
    price = 100.0
    for i in range(50):
        if i % 2 == 0:
            price *= 1.03  # up 3%
        else:
            price *= 0.99  # down 1%
        prices.append(price)

    df = pd.DataFrame({
        "ticker": ["A"] * len(prices),
        "trade_date": pd.date_range("2026-01-01", periods=len(prices)),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # At index 20+, should have valid RSI with both gains and losses
    rsi_14 = result.iloc[25]["rsi_14"]
    assert not pd.isna(rsi_14), f"RSI should be valid (not NaN) at index 25, got {rsi_14}"
    # Bigger ups than downs should give RSI moderately high (>50)
    assert 40 < rsi_14 < 90, f"mixed trend should give RSI 40-90, got {rsi_14:.1f}"


def test_rsi_downtrend() -> None:
    """Pure downtrend → RSI should be very low (near 0)."""
    prices = np.linspace(110.0, 100.0, 30)  # Monotonic decrease
    df = pd.DataFrame({
        "ticker": ["A"] * len(prices),
        "trade_date": pd.date_range("2026-01-01", periods=len(prices)),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # After 14 periods, pure downtrend should give low RSI (<30)
    rsi_14 = result.iloc[15]["rsi_14"]
    assert rsi_14 < 30, f"downtrend should give RSI <30, got {rsi_14:.1f}"


def test_rsi_no_down_days() -> None:
    """Pure uptrend (zero down-days in the window) → RSI = 100, not NaN.

    loss=0 makes gain/loss a division by zero; RSI is still well-defined (100),
    it just can't be reached by the plain division formula.
    """
    prices = np.linspace(100.0, 110.0, 30)  # Monotonic increase, no down days
    df = pd.DataFrame({
        "ticker": ["A"] * len(prices),
        "trade_date": pd.date_range("2026-01-01", periods=len(prices)),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    rsi_14 = result.iloc[15]["rsi_14"]
    assert not pd.isna(rsi_14), "RSI should not be NaN for a pure uptrend"
    assert approx(rsi_14, 100.0), f"pure uptrend should give RSI 100, got {rsi_14}"


def test_rsi_flat_prices() -> None:
    """Perfectly flat prices (zero gain, zero loss) → RSI = 50 (neutral), not NaN."""
    prices = [100.0] * 30
    df = pd.DataFrame({
        "ticker": ["A"] * len(prices),
        "trade_date": pd.date_range("2026-01-01", periods=len(prices)),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    rsi_14 = result.iloc[15]["rsi_14"]
    assert not pd.isna(rsi_14), "RSI should not be NaN for flat prices"
    assert approx(rsi_14, 50.0), f"flat prices should give neutral RSI 50, got {rsi_14}"


def test_drawdown_calculation() -> None:
    """Drawdown: (price - running_max) / running_max. All-time high → 0, crash → negative."""
    prices = [100.0, 120.0, 110.0, 90.0, 95.0, 105.0]
    df = pd.DataFrame({
        "ticker": ["A"] * len(prices),
        "trade_date": pd.date_range("2026-01-01", periods=len(prices)),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # Row 0: no prior max, so (100 - 100) / 100 = 0
    assert approx(result.iloc[0]["drawdown"], 0.0)

    # Row 1: max is 120, price is 120 → (120 - 120) / 120 = 0
    assert approx(result.iloc[1]["drawdown"], 0.0)

    # Row 2: max is 120, price is 110 → (110 - 120) / 120 = -10/120 ≈ -0.0833
    assert approx(result.iloc[2]["drawdown"], -10.0 / 120.0, tol=1e-4)

    # Row 3: max is 120, price is 90 → (90 - 120) / 120 = -30/120 = -0.25
    assert approx(result.iloc[3]["drawdown"], -30.0 / 120.0, tol=1e-4)


def test_hl_ratio() -> None:
    """HL ratio: (high - low) / close."""
    df = pd.DataFrame({
        "ticker": ["A"] * 3,
        "trade_date": pd.date_range("2026-01-01", periods=3),
        "adj_close": [100.0, 102.0, 101.0],
        "adj_high": [105.0, 106.0, 104.0],
        "adj_low": [95.0, 98.0, 99.0],
        "adj_open": [100.0, 102.0, 101.0],
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # Row 0: (105 - 95) / 100 = 0.1
    assert approx(result.iloc[0]["hl_ratio"], 0.1)

    # Row 1: (106 - 98) / 102 = 8/102 ≈ 0.0784
    assert approx(result.iloc[1]["hl_ratio"], 8.0 / 102.0, tol=1e-4)


def test_return_windows() -> None:
    """Cumulative log returns over 21/63/126/252 day windows."""
    # Constant daily return of log(1.01)
    daily_ret = np.log(1.01)
    prices = [100.0 * (1.01 ** i) for i in range(300)]
    df = pd.DataFrame({
        "ticker": ["A"] * len(prices),
        "trade_date": pd.date_range("2026-01-01", periods=len(prices)),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # After 21 days (row 21), return_1m should be ~21 * daily_ret
    ret_1m_at_21 = result.iloc[21]["return_1m"]
    expected = 21 * daily_ret
    assert approx(ret_1m_at_21, expected, tol=1e-4), f"1m return at row 21: expected {expected:.6f}, got {ret_1m_at_21:.6f}"

    # After 63 days (row 63), return_3m should be ~63 * daily_ret
    ret_3m_at_63 = result.iloc[63]["return_3m"]
    expected = 63 * daily_ret
    assert approx(ret_3m_at_63, expected, tol=1e-4)


def test_ticker_grouping_isolation() -> None:
    """Price features computed separately per ticker (no cross-contamination)."""
    df = pd.DataFrame({
        "ticker": ["A", "A", "B", "B"],
        "trade_date": pd.date_range("2026-01-01", periods=4),
        "adj_close": [100.0, 102.0, 50.0, 52.0],
        "adj_high": [100.0, 102.0, 50.0, 52.0],
        "adj_low": [100.0, 102.0, 50.0, 52.0],
        "adj_open": [100.0, 102.0, 50.0, 52.0],
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # Ticker A: [100, 102] → log_return [NaN, log(1.02)]
    assert pd.isna(result.iloc[0]["log_return"])
    assert approx(result.iloc[1]["log_return"], np.log(102.0 / 100.0))

    # Ticker B: [50, 52] → log_return [NaN, log(1.04)], NOT log(52/102)
    assert pd.isna(result.iloc[2]["log_return"])
    assert approx(result.iloc[3]["log_return"], np.log(52.0 / 50.0))


def test_non_positive_prices_masked() -> None:
    """Non-positive prices → NaN in log_return (no div-by-zero crashes)."""
    df = pd.DataFrame({
        "ticker": ["A", "A", "A", "A"],
        "trade_date": pd.date_range("2026-01-01", periods=4),
        "adj_close": [100.0, 0.0, -50.0, 101.0],
        "adj_high": [100.0, 1.0, 1.0, 101.0],
        "adj_low": [100.0, 0.0, 0.0, 101.0],
        "adj_open": [100.0, 0.0, -50.0, 101.0],
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # Row 1: price=0 → NaN after masking
    assert pd.isna(result.iloc[1]["log_return"])

    # Row 2: price=-50 → NaN after masking
    assert pd.isna(result.iloc[2]["log_return"])


def test_fundamental_features_ratios() -> None:
    """Fundamental derived ratios: book_to_market, cash_ratio, etc.

    earnings_yield is deliberately NOT asserted here: compute_fundamental_features
    no longer computes it (see features.py comment) -- the only surviving
    definition is compute_advanced_features's post-re-anchoring 1/pl, covered
    by test_earnings_yield_recomputed_from_reanchored_pl below."""
    df = pd.DataFrame({
        "ticker": ["A"],
        "reference_date": pd.to_datetime(["2026-01-01"]),
        "market_cap": [1000.0],
        "equity": [500.0],
        "net_income": [100.0],
        "net_revenue": [1000.0],
        "cash": [200.0],
        "current_assets": [1200.0],
        "current_liabilities": [400.0],
        "total_assets": [2000.0],
        "total_debt": [600.0],
        "net_debt": [300.0],
        "gross_margin": [0.5],
        "net_margin": [0.1],
        "roe": [0.2],
        "roa": [0.05],
        "current_ratio": [1.5],
        "debt_equity": [0.6],
        "ebitda": [150.0],
    })
    result = compute_fundamental_features(df)

    # book_to_market = equity / market_cap = 500 / 1000 = 0.5
    assert approx(result.iloc[0]["book_to_market"], 0.5)
    assert "earnings_yield" not in result.columns

    # cash_ratio = cash / current_liabilities = 200 / 400 = 0.5
    assert approx(result.iloc[0]["cash_ratio"], 0.5)

    # net_debt_to_assets = net_debt / total_assets = 300 / 2000 = 0.15
    assert approx(result.iloc[0]["net_debt_to_assets"], 0.15)


_FIVE_QUARTERS = pd.to_datetime(
    ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31"])


def test_fscore_missing_input_stays_nan_not_zero() -> None:
    """A NaN raw input on an otherwise well-spaced (yoy_ok) quarter must
    produce NaN, not a real 0/1 read as 'declining'/'unprofitable'.

    Real bug, 2026-08-01 audit: f_roa_positive had NO guard at all (NaN > 0
    -> False -> 0.0), and the other four components' .where(yoy_ok) checked
    only calendar SPACING, never whether the compared values existed --
    100% of the US build's populated f_score values had >=1 missing input.
    5 quarters so shift(4) (the YoY lookback) has a real row to compare
    against; roa is NaN only on the last one."""
    df = pd.DataFrame({
        "ticker": ["A"] * 5,
        "reference_date": _FIVE_QUARTERS,
        "roa": [0.01, 0.02, 0.03, 0.04, None],
        "gross_margin": [0.5, 0.52, 0.54, 0.56, 0.6],
        "net_margin": [0.1] * 5,
        "debt_equity": [0.7, 0.68, 0.66, 0.64, 0.5],
        "current_ratio": [1.0, 1.1, 1.2, 1.3, 1.6],
        "equity": [500.0] * 5,
        "cash": [200.0] * 5,
        "current_liabilities": [400.0] * 5,
        "net_debt": [300.0] * 5,
        "total_assets": [2000.0] * 5,
        "current_assets": [1200.0] * 5,
        "net_revenue": [1000.0] * 5,
        "net_income": [100.0] * 5,
        "total_debt": [600.0] * 5,
        "roe": [0.2] * 5,
    })
    result = compute_fundamental_features(df)
    last = result.iloc[-1]

    assert pd.isna(last["f_roa_positive"])    # NaN roa -> undefined, not 0.0
    assert pd.isna(last["f_roa_improving"])
    assert pd.isna(last["f_score"])           # skipna=False: one undefined component undefines the score

    # The other components (all inputs present) still compute normally --
    # the guard only bites the component whose input is actually missing.
    assert last["f_margin_improving"] == 1.0       # 0.6 > 0.5
    assert last["f_leverage_decreasing"] == 1.0    # 0.5 < 0.7


def test_fscore_margin_col_is_swappable() -> None:
    """margin_col lets a caller route f_margin_improving off a denser column
    than gross_margin -- build_us_dataset.py passes "net_margin" (US
    gross_margin is 93.6% null; net_margin only 49.98%, 2026-08-01 audit)."""
    df = pd.DataFrame({
        "ticker": ["A"] * 5,
        "reference_date": _FIVE_QUARTERS,
        "roa": [0.01, 0.02, 0.03, 0.04, 0.05],
        "gross_margin": [np.nan] * 5,  # column present but null, like the real US frame
        "net_margin": [0.1, 0.12, 0.14, 0.16, 0.2],
        "debt_equity": [0.7, 0.68, 0.66, 0.64, 0.5],
        "current_ratio": [1.0, 1.05, 1.1, 1.15, 1.2],
        "equity": [500.0] * 5,
        "cash": [200.0] * 5,
        "current_liabilities": [400.0] * 5,
        "net_debt": [300.0] * 5,
        "total_assets": [2000.0] * 5,
        "current_assets": [1200.0] * 5,
        "net_revenue": [1000.0] * 5,
        "net_income": [100.0] * 5,
        "total_debt": [600.0] * 5,
        "roe": [0.2] * 5,
    })
    result = compute_fundamental_features(df, margin_col="net_margin")
    last = result.iloc[-1]
    assert last["f_margin_improving"] == 1.0  # 0.2 > 0.1
    assert pd.notna(last["f_score"])          # every input present -> a real, defined score

    # working_capital_ratio = (current_assets - current_liabilities) / total_assets = (1200 - 400) / 2000 = 0.4
    assert approx(result.iloc[0]["working_capital_ratio"], 0.4)


def test_fundamental_features_missing_market_cap_and_ebitda_columns() -> None:
    """market_cap/ebitda are not just sparse for the US build -- confirmed
    0% populated across the FULL 8,143-file US fundamentals corpus, so
    load_fundamentals's existing per-file dropna(how="all") drops both
    columns entirely (not merely NaN-valued). Regression guard: reading
    df["market_cap"]/df["ebitda"] when the column is genuinely ABSENT must
    produce NaN, not KeyError (docs/US_DATASET_BUILD_PLAN.md §8.0)."""
    df = pd.DataFrame({
        "ticker": ["A"] * 5,
        "reference_date": pd.date_range("2025-01-01", periods=5, freq="QE"),
        "equity": [500.0] * 5,
        "net_income": [100.0] * 5,
        "net_revenue": [1000.0] * 5,
        "cash": [200.0] * 5,
        "current_assets": [1200.0] * 5,
        "current_liabilities": [400.0] * 5,
        "total_assets": [2000.0] * 5,
        "total_debt": [600.0] * 5,
        "net_debt": [300.0] * 5,
        "gross_margin": [0.5] * 5,
        "net_margin": [0.1] * 5,
        "roe": [0.2] * 5,
        "roa": [0.05] * 5,
        "current_ratio": [1.5] * 5,
        "debt_equity": [0.6] * 5,
        # market_cap, ebitda deliberately absent
    })

    result = compute_fundamental_features(df)  # must not raise KeyError

    assert result["book_to_market"].isna().all()
    assert result["ebitda_growth_yoy"].isna().all()
    # every OTHER ratio (columns that are genuinely present) still computes normally
    assert approx(result.iloc[0]["cash_ratio"], 0.5)


def test_yoy_qoq_fscore_nan_across_a_missing_quarter() -> None:
    """revenue_growth_yoy/QoQ/f_score index by ROW position (pct_change(4)/
    diff(1)/shift(4)), not calendar time -- correct only when quarters are
    truly contiguous. A vendor-missing quarter leaves the row count unchanged
    but silently stretches the true calendar gap, mislabeling e.g. a 15-month
    gap as "YoY" (2026-07-23 audit).

    Fixture: 6 real quarterly rows, but 2021-Q1 (2021-03-31) is MISSING from
    the vendor feed -- row 4 jumps straight from 2020-12-31 to 2021-06-30.
    Every *_yoy/*_qoq/f_* column touching that stretched gap must read NaN,
    not a value computed across the wrong span.
    """
    dates = pd.to_datetime([
        "2020-03-31", "2020-06-30", "2020-09-30", "2020-12-31",
        "2021-06-30",  # 2021-03-31 missing here -- gap is ~182 days, not ~91
        "2021-09-30",
    ])
    n = len(dates)
    df = pd.DataFrame({
        "ticker": ["A"] * n,
        "reference_date": dates,
        "net_revenue": [100.0, 110.0, 105.0, 120.0, 130.0, 125.0],
        "net_income": [10.0, 12.0, 9.0, 15.0, 14.0, 13.0],
        "ebitda": [20.0] * n, "total_assets": [500.0] * n, "total_debt": [200.0] * n,
        "gross_margin": [0.5] * n, "net_margin": [0.1] * n, "roe": [0.15] * n,
        "roa": [0.05] * n, "current_ratio": [1.5] * n, "debt_equity": [0.6] * n,
        "market_cap": [1000.0] * n, "equity": [500.0] * n, "cash": [100.0] * n,
        "current_assets": [400.0] * n, "current_liabilities": [200.0] * n,
        "net_debt": [100.0] * n,
    })

    result = compute_fundamental_features(df)

    # Row 4 (2021-06-30): row-position-back-4 is row 0 (2020-03-31), a ~15-month
    # gap -- must NOT read as YoY growth, QoQ trend (row-back-1 is row 3,
    # 2020-12-31, a ~181-day gap), or a valid F-score component.
    row4 = result.iloc[4]
    assert pd.isna(row4["revenue_growth_yoy"])
    assert pd.isna(row4["earnings_growth_yoy"])
    assert pd.isna(row4["gross_margin_yoy_1q"])
    assert pd.isna(row4["f_roa_improving"])
    assert pd.isna(row4["f_score"])

    # Row 3 (2020-12-31): row-back-1 is row 2 (2020-09-30), a real ~92-day
    # quarter -- QoQ must still compute normally, unaffected by a LATER gap.
    assert not pd.isna(result.iloc[3]["gross_margin_yoy_1q"])

    # Row 5 (2021-09-30): row-back-4 is row 1 (2020-06-30) -- still spans the
    # missing quarter, so still NaN.
    assert pd.isna(result.iloc[5]["revenue_growth_yoy"])
    # Row 5's row-back-1 is row 4 (2021-06-30), a real ~92-day quarter -- QoQ
    # recovers on the very next row after the gap.
    assert not pd.isna(result.iloc[5]["gross_margin_yoy_1q"])


def test_recompute_valuation_daily_rescales_by_price_factor() -> None:
    """pl/pvp/market_cap scale by close/close_price; book_to_market by its inverse."""
    df = pd.DataFrame({
        "ticker": ["A"],
        "trade_date": pd.to_datetime(["2026-01-01"]),
        "reference_date": pd.to_datetime(["2026-01-01"]),
        "fundamentals_available_date": pd.to_datetime(["2026-01-01"]),
        "close": [110.0],
        "close_price": [100.0],
        "pl": [10.0],
        "pvp": [2.0],
        "market_cap": [1000.0],
        "net_debt": [200.0],
        "ev_ebit": [12.0],
        "book_to_market": [0.55],
    })
    result = recompute_valuation_daily(df)

    factor = 110.0 / 100.0
    assert approx(result.iloc[0]["pl"], 10.0 * factor)
    assert approx(result.iloc[0]["pvp"], 2.0 * factor)
    assert approx(result.iloc[0]["market_cap"], 1000.0 * factor)
    assert approx(result.iloc[0]["book_to_market"], 0.55 / factor)

    # ev_ebit rebuilt algebraically from the API's own EV, not scaled directly
    ev_api = 1000.0 + 200.0
    denom = ev_api / 12.0
    expected_ev_ebit = (1000.0 * factor + 200.0) / denom
    assert approx(result.iloc[0]["ev_ebit"], expected_ev_ebit)

    assert result.iloc[0]["has_fundamentals"] == 1.0
    assert "close_price" not in result.columns


def test_recompute_valuation_daily_no_fundamentals_flag() -> None:
    """Rows with no filing (reference_date NaT) get has_fundamentals=0."""
    df = pd.DataFrame({
        "ticker": ["A"],
        "trade_date": pd.to_datetime(["2026-01-01"]),
        "reference_date": pd.to_datetime([None]),
        "fundamentals_available_date": pd.to_datetime([None]),
        "close": [110.0],
        "close_price": [np.nan],
        "pl": [np.nan],
        "market_cap": [np.nan],
        "net_debt": [np.nan],
    })
    result = recompute_valuation_daily(df)

    assert result.iloc[0]["has_fundamentals"] == 0.0


def _advanced_features_fixture(n_rows: int) -> pd.DataFrame:
    """Minimal single-ticker frame with every column compute_advanced_features touches."""
    dates = pd.date_range("2026-01-01", periods=n_rows, freq="D")
    _base_volatility = [0.1, 0.2, 0.05, 0.3, 0.15, 0.25]
    # Cycles the same 6-value pattern for n_rows > 6 (identical to the plain
    # slice for n_rows <= 6, so every existing small-n caller is unaffected).
    volatility = (_base_volatility * ((n_rows // len(_base_volatility)) + 1))[:n_rows]
    return pd.DataFrame({
        "ticker": ["A"] * n_rows,
        "sector": ["Tech"] * n_rows,
        "trade_date": dates,
        "reference_date": dates,
        "fundamentals_available_date": dates - pd.Timedelta(days=45),
        "div_value_recent": [0.5] * n_rows,
        "div_value_12m": [0.5] * n_rows,
        "lpa": [1.0] * n_rows,
        "ebitda": [100.0] * n_rows,
        "shares_outstanding": [1000.0] * n_rows,
        "volume": [1_000_000.0] * n_rows, "volume_adjusted": [1_000_000.0] * n_rows,
        "net_revenue": [500.0] * n_rows,
        "net_income": [50.0] * n_rows,
        "revenue_growth_yoy": [0.05] * n_rows,
        "earnings_growth_yoy": [0.03] * n_rows,
        "volatility_20d": volatility,
        "volatility_60d": volatility,
        "adj_close": [100.0 + i for i in range(n_rows)],
        "pl": [10.0] * n_rows,
        "drawdown": [0.0] * n_rows,
        "pvp": [2.0] * n_rows,
        "roe": [0.15] * n_rows,
        "debt_equity": [0.5] * n_rows,
        "div_yield_12m": [0.03] * n_rows,
        "return_1m": [0.01] * n_rows,
        "return_3m": [0.02] * n_rows,
        "return_12m": [0.05] * n_rows,
        "net_margin": [0.1] * n_rows,
        "roa": [0.05] * n_rows,
        "selic": [0.1] * n_rows,
        "cagr_earnings_5y_final": [5.0] * n_rows,
        "cagr_revenue_5y_final": [3.0] * n_rows,
    })


def test_volatility_percentile_no_lookahead() -> None:
    """volatility_20d_percentile at row i must not depend on rows after i (T1 regression guard:
    a plain .rank(pct=True) here would rank each row against the ticker's future volatility too).

    Fixture must exceed PERCENTILE_MIN_PERIODS (60) or every row is NaN
    warm-up and the comparison below would pass vacuously (NaN == NaN)
    without exercising the actual no-lookahead logic."""
    df = _advanced_features_fixture(100)

    full = compute_advanced_features(df.copy())
    truncated = compute_advanced_features(df.iloc[:65].copy())

    check_rows = range(60, 65)  # past warm-up in the truncated (65-row) series too
    for i in check_rows:
        assert approx(
            full.iloc[i]["volatility_20d_percentile"],
            truncated.iloc[i]["volatility_20d_percentile"],
        )
        assert approx(
            full.iloc[i]["volatility_60d_percentile"],
            truncated.iloc[i]["volatility_60d_percentile"],
        )
    # sanity: the compared rows aren't trivially all-NaN (which would pass
    # the equality check above without exercising the actual logic)
    assert full["volatility_20d_percentile"].iloc[list(check_rows)].notna().any()
    assert full["volatility_60d_percentile"].iloc[list(check_rows)].notna().any()


def _fill_advanced_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Constant-fill every column compute_advanced_features touches but this
    test doesn't care about, so callers only need to set up the columns
    relevant to what they're testing."""
    defaults = {
        "div_value_recent": 0.5, "div_value_12m": 0.5, "lpa": 1.0, "ebitda": 100.0, "shares_outstanding": 1000.0,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "net_revenue": 500.0, "net_income": 50.0, "revenue_growth_yoy": 0.05,
        "earnings_growth_yoy": 0.03, "volatility_20d": 0.1, "volatility_60d": 0.1,
        "adj_close": 100.0, "pl": 10.0, "drawdown": 0.0, "pvp": 2.0, "roe": 0.15,
        "debt_equity": 0.5, "div_yield_12m": 0.03, "return_1m": 0.01, "return_3m": 0.02,
        "return_12m": 0.05, "net_margin": 0.1, "roa": 0.05, "selic": 0.1,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
    if "fundamentals_available_date" not in df.columns:
        # days_since_fundamental is keyed off this (not reference_date) --
        # default it alongside reference_date where the fixture set one, so
        # unrelated tests that don't care about staleness still get a valid
        # (non-crashing) subtraction.
        df["fundamentals_available_date"] = df["reference_date"] if "reference_date" in df.columns else pd.Timestamp("2020-01-01")
    return df


def test_trend_4q_uses_real_quarters_not_daily_rows() -> None:
    """roe_trend_4q (and friends) must diff over 4 fiscal quarters, not 4 rows
    of the daily panel. Fundamentals are forward-filled for ~60 trading days
    between filings, so diffing raw daily rows is 0 almost every day with a
    spurious blip for the few rows right after a new filing lands."""
    quarter_ends = pd.to_datetime(
        ["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31", "2024-06-30"]
    )
    roe_by_quarter = [8.0, 9.0, 9.5, 10.0, 12.0, 15.0]

    rows = []
    for qe, roe in zip(quarter_ends, roe_by_quarter):
        for d in pd.date_range(qe, periods=60):  # forward-filled daily rows within the quarter
            rows.append({"trade_date": d, "reference_date": qe, "roe": roe})
    df = pd.DataFrame(rows)
    df["ticker"] = "A"
    df["sector"] = "Tech"
    df = _fill_advanced_feature_columns(df)

    result = compute_advanced_features(df)

    # First 4 quarters have no filing 4 quarters back yet -> NaN, not 0
    for qe in quarter_ends[:4]:
        block = result.loc[result["reference_date"] == qe, "roe_trend_4q"]
        assert block.isna().all(), f"{qe}: expected NaN (no quarter 4 back yet)"

    # 5th quarter (2024-03-31): 12.0 - 8.0 = 4.0, constant across every daily
    # row of the quarter -- not just a 4-row blip right after the filing
    block5 = result.loc[result["reference_date"] == quarter_ends[4], "roe_trend_4q"]
    assert (block5 == 4.0).all()

    # 6th quarter (2024-06-30): 15.0 - 9.0 = 6.0
    block6 = result.loc[result["reference_date"] == quarter_ends[5], "roe_trend_4q"]
    assert (block6 == 6.0).all()

    # Regression guard against the old daily-row bug: every row within a
    # quarter must share the exact same trend value (dropna=False so an
    # all-NaN quarter also counts as "consistent").
    per_quarter_values = result.groupby("reference_date")["roe_trend_4q"].nunique(dropna=False)
    assert (per_quarter_values <= 1).all(), "trend value must be constant within a quarter"


def test_n_quarters_available_counts_real_filings() -> None:
    """n_quarters_available: cumulative count of distinct reference_date (quarterly filings)
    per ticker, expanding/non-decreasing, NaN before the first filing. That stretch once held
    the ticker's FINAL count plus one, i.e. how long the company would go on filing."""
    quarter_ends = pd.to_datetime(
        ["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31"]
    )
    rows = []
    for qe in quarter_ends:
        for d in pd.date_range(qe, periods=60):
            rows.append({
                "ticker": "A", "trade_date": d, "reference_date": qe,
                "fundamentals_available_date": qe + pd.Timedelta(days=45),
                "div_value_recent": 0.5, "div_value_12m": 0.5, "lpa": 1.0, "ebitda": 100.0,
                "shares_outstanding": 1000.0, "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
                "net_revenue": 500.0, "net_income": 50.0,
                "revenue_growth_yoy": 0.05, "earnings_growth_yoy": 0.03,
                "volatility_20d": 0.1, "volatility_60d": 0.1, "adj_close": 100.0,
                "pl": 10.0, "drawdown": 0.0, "pvp": 2.0, "roe": 0.15, "debt_equity": 0.5,
                "div_yield_12m": 0.03, "return_1m": 0.01, "return_3m": 0.02,
                "return_12m": 0.05, "net_margin": 0.1, "roa": 0.05, "selic": 0.1,
                "cagr_earnings_5y_final": 5.0, "cagr_revenue_5y_final": 3.0,
            })
    before = [{**rows[0], "trade_date": pd.Timestamp("2023-03-01") + pd.Timedelta(days=i),
               "reference_date": pd.NaT, "fundamentals_available_date": pd.NaT} for i in range(5)]
    df = pd.DataFrame(before + rows)

    result = compute_advanced_features(df)
    unfiled = result["reference_date"].isna()
    assert unfiled.sum() == 5 and result.loc[unfiled, "n_quarters_available"].isna().all()
    result = result[~unfiled]

    # Within each quarter block (reference_date), n_quarters_available must be constant
    for i, qe in enumerate(quarter_ends):
        block = result.loc[result["reference_date"] == qe, "n_quarters_available"]
        assert (block == i + 1).all(), f"quarter {i} should have count {i+1}"

    # Non-decreasing within ticker
    assert (result.sort_values("trade_date").groupby("ticker")["n_quarters_available"].diff().fillna(0) >= 0).all()

    # No NaN
    assert result["n_quarters_available"].notna().all()


def test_n_quarters_available_separate_tickers() -> None:
    """n_quarters_available counts per ticker independently (no bleed)."""
    rows = []
    for ticker in ("A", "B"):
        for qe in pd.to_datetime(["2023-03-31", "2023-06-30"]):
            for d in pd.date_range(qe, periods=20):
                rows.append({
                    "ticker": ticker, "trade_date": d, "reference_date": qe,
                    "fundamentals_available_date": qe + pd.Timedelta(days=45),
                    "div_value_recent": 0.5, "div_value_12m": 0.5, "lpa": 1.0, "ebitda": 100.0,
                    "shares_outstanding": 1000.0, "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
                    "net_revenue": 500.0, "net_income": 50.0,
                    "revenue_growth_yoy": 0.05, "earnings_growth_yoy": 0.03,
                    "volatility_20d": 0.1, "volatility_60d": 0.1, "adj_close": 100.0,
                    "pl": 10.0, "drawdown": 0.0, "pvp": 2.0, "roe": 0.15, "debt_equity": 0.5,
                    "div_yield_12m": 0.03, "return_1m": 0.01, "return_3m": 0.02,
                    "return_12m": 0.05, "net_margin": 0.1, "roa": 0.05, "selic": 0.1,
                    "cagr_earnings_5y_final": 5.0, "cagr_revenue_5y_final": 3.0,
                })
    df = pd.DataFrame(rows)

    result = compute_advanced_features(df)

    # Both tickers should have count 1 in their first quarter, count 2 in second
    a1 = result[(result["ticker"] == "A") & (result["reference_date"] == pd.Timestamp("2023-03-31"))]["n_quarters_available"]
    b1 = result[(result["ticker"] == "B") & (result["reference_date"] == pd.Timestamp("2023-03-31"))]["n_quarters_available"]
    assert (a1 == 1).all()
    assert (b1 == 1).all()

    a2 = result[(result["ticker"] == "A") & (result["reference_date"] == pd.Timestamp("2023-06-30"))]["n_quarters_available"]
    b2 = result[(result["ticker"] == "B") & (result["reference_date"] == pd.Timestamp("2023-06-30"))]["n_quarters_available"]
    assert (a2 == 2).all()
    assert (b2 == 2).all()


def test_cagr_defined_flags() -> None:
    """cagr_earnings_defined and cagr_revenue_defined equal notna() of their *_final columns."""
    df = _advanced_features_fixture(6)
    df["cagr_earnings_5y_final"] = [np.nan, 5.0, np.nan, 3.0, np.nan, 2.0]
    df["cagr_revenue_5y_final"] = [1.0, np.nan, 3.0, np.nan, 5.0, np.nan]

    result = compute_advanced_features(df)

    assert (result["cagr_earnings_defined"] == df["cagr_earnings_5y_final"].notna().astype(float)).all()
    assert (result["cagr_revenue_defined"] == df["cagr_revenue_5y_final"].notna().astype(float)).all()
    assert result["cagr_earnings_defined"].isin([0, 1]).all()
    assert result["cagr_revenue_defined"].isin([0, 1]).all()


def test_days_since_fundamental_keyed_to_availability_not_quarter_end() -> None:
    """days_since_fundamental must measure staleness from when the market
    actually SAW the filing (fundamentals_available_date, real CVM receipt
    or statutory fallback), not from reference_date (the fiscal quarter-end
    the numbers describe) -- those differ by the 45-90+ day filing lag
    itself, so keying off reference_date silently understated true
    information age by that whole lag on every row."""
    df = _advanced_features_fixture(3)
    df["fundamentals_available_date"] = df["reference_date"] + pd.Timedelta(days=45)

    result = compute_advanced_features(df)

    expected = (df["trade_date"] - df["fundamentals_available_date"]).dt.days
    assert (result["days_since_fundamental"] == expected).all()
    # Regression guard: must NOT equal the old (reference_date-keyed) formula
    wrong = (df["trade_date"] - df["reference_date"]).dt.days
    assert not (result["days_since_fundamental"] == wrong).any()


def test_dividend_coverage_ratio_nan_when_no_dividend() -> None:
    """dividend_coverage_ratio must be NaN, not an astronomically large finite
    number, when a ticker pays no dividend (div_value_12m == 0 -- the
    ordinary case for ~27% of the real dataset's rows, not rare distress).

    Regression test: the old `ebitda / (div_value_recent * shares_outstanding
    + 1e-8)` formula computed ebitda/1e-8 in that case -- a finite value up to
    ~1e8x inflated (confirmed up to 2.3e15 in the real dataset), which
    clean_dataset's inf->NaN pass can never catch because it's never literally
    inf. "Coverage" is undefined without a dividend to cover, not infinite.
    """
    df = _advanced_features_fixture(2)
    df["div_value_12m"] = [0.0, 0.5]  # row 0: no dividend in trailing window, row 1: real dividend

    result = compute_advanced_features(df)

    assert pd.isna(result.iloc[0]["dividend_coverage_ratio"])
    expected = 100.0 / (0.5 * 1000.0)  # ebitda / (div_value_recent * shares_outstanding)
    assert approx(result.iloc[1]["dividend_coverage_ratio"], expected)


def test_dividend_coverage_and_ebitda_margin_nan_when_ebitda_column_absent() -> None:
    """Same absent-column case as
    test_fundamental_features_missing_market_cap_and_ebitda_columns, but for
    compute_advanced_features's two direct df["ebitda"] reads -- confirmed
    0% populated across the full US corpus, so the column simply doesn't
    exist post-load (docs/US_DATASET_BUILD_PLAN.md §8.0)."""
    df = _advanced_features_fixture(2)
    df = df.drop(columns=["ebitda"])

    result = compute_advanced_features(df)  # must not raise KeyError

    assert result["dividend_coverage_ratio"].isna().all()
    assert result["ebitda_margin"].isna().all()


def test_ratio_columns_nan_when_denominator_near_zero() -> None:
    """5 more `x / (y + 1e-8)` ratios had the exact same failure mode already
    fixed for dividend_coverage_ratio above: a near-zero denominator produced
    a finite-but-astronomical value (confirmed up to 1e15-1e16 in the real
    dataset for these columns) instead of NaN, because +1e-8 is a
    division-by-zero guard, not a "this ratio is undefined" guard -- and a
    near-zero denominator is the ORDINARY case for these columns (a
    break-even quarter, zero growth, etc.), not rare distress.

    Regression test for _safe_ratio(): each column must read NaN when its
    denominator is ~0, and the correct finite value otherwise.
    """
    cases = [
        # (result column, column to zero out, expected value on the "real" row)
        ("payout_ratio", "lpa", 0.5 / 1.0),
        ("revenue_per_earning", "net_income", 500.0 / 50.0),
        # *100 because ebitda_margin is a PERCENT, like every sibling margin. This case
        # previously expected the bare fraction (0.2) and so locked in the 100x bug it was
        # meant to guard against -- see DATA_LAYER_CORRECTNESS_PLAN.md S2c.
        ("ebitda_margin", "net_revenue", 100.0 / 500.0 * 100),
        ("peg_ratio", "earnings_growth_yoy", 10.0 / (0.03 * 100)),
        ("pvp_to_roe_ratio", "roe", 2.0 / 0.15),
        ("earnings_yield", "pl", 1.0 / 10.0),
    ]
    for result_col, denom_col, expected_real in cases:
        df = _advanced_features_fixture(2)
        real_value = df[denom_col].iloc[1]
        df[denom_col] = [0.0, real_value]

        result = compute_advanced_features(df)

        assert pd.isna(result.iloc[0][result_col]), f"{result_col}: expected NaN when {denom_col}==0"
        assert approx(result.iloc[1][result_col], expected_real), (
            f"{result_col}: expected {expected_real}, got {result.iloc[1][result_col]}"
        )


def test_adj_close_precision_degraded_flag() -> None:
    """Flags rows where adj_close is quantized to the 2-decimal vendor
    precision floor (e.g. 0.03) -- the case where a real price move gets
    silently rounded away into a spurious flat log_return. Also flags NaN
    and exact-zero adj_close (§2a, DATA_LAYER_CORRECTNESS_PLAN.md): these
    used to slip through unflagged (NaN>0 and 0.0>0 are both False, so the
    old near_floor-only definition could never fire on either), which let
    them reach ml_dataset.parquet looking untouched even though
    validate_prices explicitly excludes adj_* from its own NaN check on the
    assumption "already flagged downstream via this column". Must NOT flag
    a genuinely tiny but full-precision value (e.g. TIMS3-style 0.000568 --
    a real number, not a rounding artifact, confirmed 2026-07-14 by checking
    it's never exactly equal to its own 2-decimal rounding)."""
    df = pd.DataFrame({
        "ticker": ["A"] * 7,
        "trade_date": pd.date_range("2026-01-01", periods=7),
        "adj_close": [0.0, 0.03, 0.04, 0.000568, 6.20, 100.0, np.nan],
        "adj_high": [0.0, 0.03, 0.04, 0.000568, 6.20, 100.0, np.nan],
        "adj_low": [0.0, 0.03, 0.04, 0.000568, 6.20, 100.0, np.nan],
        "adj_open": [0.0, 0.03, 0.04, 0.000568, 6.20, 100.0, np.nan],
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    assert list(result["adj_close_precision_degraded"]) == [1, 1, 1, 0, 0, 0, 1]
    assert result["adj_close_precision_degraded"].isin([0, 1]).all()


def test_div_yield_12m_window_is_calendar_year_not_252_days() -> None:
    """div_yield_12m must cover a true trailing calendar year (365d).

    Regression test: the window used to be np.timedelta64(252, "D") — a
    number carried over from the 252-trading-day-ROW windows used elsewhere
    in this file (return_12m etc.), but this function windows by calendar
    date (searchsorted over ex_date), not row count. 252 calendar days is
    ~8.3 months, so an annual dividend payer would silently read
    div_yield_12m=0 for the last ~3.7 months of every year. A dividend paid
    300 days ago (within a real 12-month window, outside the old 252d one)
    must still be counted.
    """
    dates = pd.date_range("2020-01-01", periods=370, freq="D")
    dataset = pd.DataFrame({"ticker": "A", "trade_date": dates, "adj_close": 10.0, "close": 10.0})
    dividends = pd.DataFrame({
        "ticker": ["A"], "ex_date": [pd.Timestamp("2020-01-01")], "value_per_share": [1.0],
    })

    result = compute_dividend_features(dataset, dividends)

    row_300d = result[result["trade_date"] == pd.Timestamp("2020-01-01") + pd.Timedelta(days=300)]
    assert row_300d["div_count_12m"].iloc[0] == 1
    assert approx(row_300d["div_yield_12m"].iloc[0], 0.1)

    # past a real 365-day year, the dividend correctly rolls off the window
    row_366d = result[result["trade_date"] == pd.Timestamp("2020-01-01") + pd.Timedelta(days=366)]
    assert row_366d["div_count_12m"].iloc[0] == 0
    assert approx(row_366d["div_yield_12m"].iloc[0], 0.0)


def test_div_yield_12m_uses_nominal_price_at_ex_date_not_todays_adj_close() -> None:
    """div_yield_12m must divide each dividend by the nominal (raw "close")
    price AT ITS OWN ex-date, not by today's adj_close.

    Regression test (2026-07-23 audit): adj_close is discounted backward by
    every dividend/split since, so dividing a historical nominal payment by
    it overstates yield the further back in time the row sits. Fixture: a
    stock whose raw close is flat at 10.0 throughout (no split), but whose
    adj_close has since been discounted to 4.0 by later dividends (simulating
    a heavily-adjusted deep-history row). The true yield on the R$1.00
    dividend was always 1.0/10.0 = 10% -- never 1.0/4.0 = 25%, which is what
    dividing by adj_close would (wrongly) produce.
    """
    dates = pd.date_range("2020-01-01", periods=200, freq="D")
    dataset = pd.DataFrame({
        "ticker": "A", "trade_date": dates,
        "close": 10.0,       # nominal price, flat -- no split ever happened
        "adj_close": 4.0,    # heavily discounted by dividends paid AFTER this window
    })
    dividends = pd.DataFrame({
        "ticker": ["A"], "ex_date": [pd.Timestamp("2020-01-01")], "value_per_share": [1.0],
    })

    result = compute_dividend_features(dataset, dividends)

    row_100d = result[result["trade_date"] == pd.Timestamp("2020-01-01") + pd.Timedelta(days=100)]
    assert approx(row_100d["div_yield_12m"].iloc[0], 0.10)   # 1.0 / close(10.0), not 1.0 / adj_close(4.0)


def test_div_yield_12m_unaffected_by_split_inside_trailing_window() -> None:
    """A split falling inside the trailing 365-day window must not distort
    div_yield_12m: each dividend's yield is computed against the raw close
    AT ITS OWN ex-date, so a pre-split (large nominal) and a post-split
    (small nominal) dividend are each correctly normalized before summing --
    unlike summing raw value_per_share and dividing by one post-split price,
    which overstates yield for up to a year after every split.
    """
    dates = pd.date_range("2020-01-01", periods=200, freq="D")
    # Simulate a 1:10 split on day 100: raw close drops from 100 to 10.
    close = [100.0] * 100 + [10.0] * 100
    dataset = pd.DataFrame({
        "ticker": "A", "trade_date": dates, "close": close, "adj_close": 10.0,
    })
    dividends = pd.DataFrame({
        "ticker": ["A", "A"],
        # Pre-split dividend (large nominal, matches the R$100 pre-split price)
        # and post-split dividend (small nominal, matches the R$10 post-split price).
        "ex_date": [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-04-20")],
        "value_per_share": [5.0, 0.5],
    })

    result = compute_dividend_features(dataset, dividends)

    # Both dividends represent the same true 5% yield at their own ex-date price
    # (5.0/100.0 and 0.5/10.0) -- summed trailing yield should be ~10%, not the
    # distorted ~55% that (5.0 + 0.5) / 10.0 (today's post-split price) would give.
    last_row = result.iloc[-1]
    assert approx(last_row["div_yield_12m"], 0.10, tol=1e-3)


def test_div_value_12m_is_trailing_nominal_sum_not_single_event() -> None:
    """div_value_12m must be the TRAILING-12M SUM of nominal per-share
    dividends -- not div_value_recent's single most-recent payment.

    Regression test (2026-07-24 audit): payout_ratio/dividend_coverage_ratio
    used div_value_recent (the single latest ex-date's value_per_share) as
    if it were the whole year's dividend -- correct only for an annual payer,
    and wrong (understated) for any company paying quarterly or more often.
    Fixture: 3 quarterly dividends of 0.5 each inside the trailing window;
    div_value_12m must read their SUM (1.5), while div_value_recent (merged
    upstream by merge_dividends, not recomputed here) would only ever have
    read the latest single payment (0.5)."""
    dates = pd.date_range("2020-01-01", periods=280, freq="D")
    dataset = pd.DataFrame({"ticker": "A", "trade_date": dates, "adj_close": 10.0, "close": 10.0})
    dividends = pd.DataFrame({
        "ticker": ["A", "A", "A"],
        "ex_date": pd.to_datetime(["2020-01-01", "2020-04-01", "2020-07-01"]),
        "value_per_share": [0.5, 0.5, 0.5],
    })

    result = compute_dividend_features(dataset, dividends)

    last_row = result.iloc[-1]
    assert approx(last_row["div_value_12m"], 1.5), (
        "must sum all 3 trailing dividends, not read only the most recent one"
    )
    assert last_row["div_count_12m"] == 3


def test_div_value_12m_zero_when_no_dividends_collected() -> None:
    """A ticker with no dividends collected at all (dividends df has zero
    rows for it) must read div_value_12m=0.0, matching div_yield_12m/
    div_count_12m's existing no-dividend convention -- else
    compute_advanced_features's payout_ratio/dividend_coverage_ratio would
    KeyError on this column for any ticker in that branch."""
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    dataset = pd.DataFrame({"ticker": "A", "trade_date": dates, "adj_close": 10.0, "close": 10.0})
    dividends = pd.DataFrame({
        "ticker": pd.Series(dtype=str), "ex_date": pd.Series(dtype="datetime64[ns]"),
        "value_per_share": pd.Series(dtype=float),
    })

    result = compute_dividend_features(dataset, dividends)

    assert (result["div_value_12m"] == 0.0).all()


def test_earnings_yield_recomputed_from_reanchored_pl() -> None:
    """The only surviving earnings_yield definition (compute_advanced_features,
    1/(pl + 1e-8)) computes correctly. Regression coverage for the dead-code
    fix: compute_fundamental_features used to also define earnings_yield as
    net_income/market_cap, always silently overwritten by this one -- removed
    2026-07-15 since nothing ever read the first value."""
    df = _advanced_features_fixture(2)
    df["pl"] = [10.0, 4.0]

    result = compute_advanced_features(df)

    assert approx(result.iloc[0]["earnings_yield"], 1.0 / 10.0, tol=1e-6)
    assert approx(result.iloc[1]["earnings_yield"], 1.0 / 4.0, tol=1e-6)


def test_overnight_gap_intraday_return_decompose_log_return() -> None:
    """overnight_gap (prior close -> today's open) + intraday_return (today's
    open -> today's close) must sum exactly to log_return -- they're a
    decomposition of the same close-to-close move, not independent signals."""
    df = pd.DataFrame({
        "ticker": ["A"] * 3,
        "trade_date": pd.date_range("2026-01-01", periods=3),
        "adj_close": [100.0, 102.0, 101.0],
        "adj_high": [100.0, 103.0, 102.0],
        "adj_low": [99.0, 101.0, 100.0],
        "adj_open": [100.0, 99.0, 103.0],
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # Row 1: overnight_gap = log(open_1/close_0) = log(99/100); intraday_return
    # = log(close_1/open_1) = log(102/99)
    assert approx(result.iloc[1]["overnight_gap"], np.log(99.0 / 100.0), tol=1e-9)
    assert approx(result.iloc[1]["intraday_return"], np.log(102.0 / 99.0), tol=1e-9)
    assert approx(
        result.iloc[1]["overnight_gap"] + result.iloc[1]["intraday_return"],
        result.iloc[1]["log_return"],
        tol=1e-9,
    )
    # Row 2: same identity, different numbers
    assert approx(
        result.iloc[2]["overnight_gap"] + result.iloc[2]["intraday_return"],
        result.iloc[2]["log_return"],
        tol=1e-9,
    )
    # Row 0: no prior close -> overnight_gap NaN; intraday_return is same-day
    # open->close and doesn't need a prior close, so it's real
    assert pd.isna(result.iloc[0]["overnight_gap"])
    assert approx(result.iloc[0]["intraday_return"], np.log(100.0 / 100.0), tol=1e-9)


def test_overnight_gap_nan_across_large_calendar_gap() -> None:
    """overnight_gap shares log_return's prior-close reference, so it needs
    the identical MAX_RETURN_GAP_DAYS guard -- a raw-data hole would otherwise
    fake a multi-year gap as a single overnight move, same failure mode as
    log_return's own gap bug."""
    from src.build_dataset.features import MAX_RETURN_GAP_DAYS

    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2025-06-01"])
    df = pd.DataFrame({
        "ticker": ["A"] * 3,
        "trade_date": dates,
        "adj_close": [10.0, 10.5, 50.0],
        "adj_high": [10.0, 10.5, 50.0],
        "adj_low": [10.0, 10.5, 50.0],
        "adj_open": [10.0, 10.5, 50.0],
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    assert not pd.isna(result.iloc[1]["overnight_gap"])  # normal 1-day gap
    assert pd.isna(result.iloc[2]["overnight_gap"]), "gap exceeding MAX_RETURN_GAP_DAYS must be NaN"
    assert MAX_RETURN_GAP_DAYS < (dates[2] - dates[1]).days


def test_price_vs_ma_ratios() -> None:
    """price_vs_ma20/60 = adj_close / ma_20 / ma_60 -- scale-free by
    construction (R$/R$ cancels), unlike the raw ma_20/ma_60 levels."""
    prices = [100.0 + i * 0.5 for i in range(100)]
    df = pd.DataFrame({
        "ticker": ["A"] * 100,
        "trade_date": pd.date_range("2026-01-01", periods=100),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    assert pd.isna(result.iloc[10]["price_vs_ma20"]), "ma_20 not yet defined"
    expected = prices[19] / np.mean(prices[0:20])
    assert approx(result.iloc[19]["price_vs_ma20"], expected, tol=1e-6)
    expected60 = prices[59] / np.mean(prices[0:60])
    assert approx(result.iloc[59]["price_vs_ma60"], expected60, tol=1e-6)


def test_true_range_ratio() -> None:
    """True range: max(high-low, |high-prev_close|, |low-prev_close|) / close.
    Unlike hl_ratio, catches a gap day where the intraday range is tight but
    price gapped away from the prior close overnight."""
    df = pd.DataFrame({
        "ticker": ["A"] * 3,
        "trade_date": pd.date_range("2026-01-01", periods=3),
        # Row 0->1: gaps from close=100 up to a 118-120 range (tight intraday
        # range of 2, but a 18-20pt jump from the prior close) -- hl_ratio
        # alone would read this as a quiet day.
        "adj_close": [100.0, 119.0, 119.5],
        "adj_high": [101.0, 120.0, 120.0],
        "adj_low": [99.0, 118.0, 119.0],
        "adj_open": [100.0, 119.0, 119.5],
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    # Row 0: no prior close, true range is just intraday range: (101-99)/100
    assert approx(result.iloc[0]["true_range_ratio"], 2.0 / 100.0, tol=1e-6)

    # Row 1: max(120-118, |120-100|, |118-100|) = max(2, 20, 18) = 20; /119
    assert approx(result.iloc[1]["true_range_ratio"], 20.0 / 119.0, tol=1e-6)

    # Row 2: no gap, max(120-119, |120-119|, |119-119|) = 1; /119.5
    assert approx(result.iloc[2]["true_range_ratio"], 1.0 / 119.5, tol=1e-6)


def test_volatility_ratio_20_60() -> None:
    """volatility_ratio_20_60 = volatility_20d / volatility_60d -- a regime
    signal (expanding vs. contracting vol), independent of the raw formulas
    already covered by test_volatility."""
    rng = np.random.default_rng(0)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 100)))
    df = pd.DataFrame({
        "ticker": ["A"] * 100,
        "trade_date": pd.date_range("2026-01-01", periods=100),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": 1_000_000.0, "volume_adjusted": 1_000_000.0,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    row = 80
    expected = result.iloc[row]["volatility_20d"] / result.iloc[row]["volatility_60d"]
    assert approx(result.iloc[row]["volatility_ratio_20_60"], expected, tol=1e-9)


def test_volume_ratio_20d() -> None:
    """volume_ratio_20d flags unusual volume relative to a ticker's own recent norm. The raw
    volume quadruples at a 1:4 split on row 22, which is not unusual trading."""
    volumes = [1_000_000.0] * 25 + [5_000_000.0]  # a spike on the last day
    raw_volumes = [v / 4 for v in volumes[:22]] + volumes[22:]
    prices = [100.0] * 26
    df = pd.DataFrame({
        "ticker": ["A"] * 26,
        "trade_date": pd.date_range("2026-01-01", periods=26),
        "adj_close": prices,
        "adj_high": prices,
        "adj_low": prices,
        "adj_open": prices,
        "volume": raw_volumes, "volume_adjusted": volumes,
        "traded_amount": 100_000_000.0,
    })
    result = compute_price_features(df)

    assert pd.isna(result.iloc[10]["volume_ratio_20d"]), "window (20) not yet filled"
    assert not pd.isna(result.iloc[19]["volume_ratio_20d"]), "window filled from row 19 on"
    assert approx(result.iloc[24]["volume_ratio_20d"], 1.0, tol=1e-6), "steady volume -> ratio ~1"
    assert result.iloc[25]["volume_ratio_20d"] > 4.0, "5x spike day should read clearly > 1"

    # adjusted count rounded to 0 by later reverse splits: traded_amount takes over
    df["volume_adjusted"] = 0
    df["traded_amount"] = [v * 100 for v in volumes]
    lost = compute_price_features(df)["volume_ratio_20d"]
    assert approx(lost.iloc[24], 1.0, tol=1e-6) and lost.iloc[25] > 4.0


def test_price_percentile_1y_no_lookahead() -> None:
    """price_percentile_1y must not depend on rows after it -- same
    no-lookahead guard as test_volatility_percentile_no_lookahead, and it
    must use its own 1-year window, not silently alias price_percentile_5y.

    Fixture must exceed PERCENTILE_MIN_PERIODS (60) or every row is NaN
    warm-up and the comparison below would pass vacuously (NaN == NaN)
    without exercising the actual no-lookahead logic."""
    df = _advanced_features_fixture(100)

    full = compute_advanced_features(df.copy())
    truncated = compute_advanced_features(df.iloc[:65].copy())

    check_rows = range(60, 65)  # past warm-up in the truncated (65-row) series too
    for i in check_rows:
        assert approx(
            full.iloc[i]["price_percentile_1y"],
            truncated.iloc[i]["price_percentile_1y"],
        )
    assert full["price_percentile_1y"].iloc[list(check_rows)].notna().any()
    # adj_close is monotonically increasing in the fixture -> percentile
    # should be monotonically non-decreasing too, over the non-NaN (past
    # warm-up) suffix -- distinct from the 5y column isn't asserted (both
    # legitimately hit 1.0 once the window is dominated by the monotonic
    # trend) -- the no-lookahead property above is the meaningful check.
    assert full["price_percentile_1y"].dropna().is_monotonic_increasing


def test_price_percentile_masks_nonpositive_adjclose() -> None:
    """A precision-floor adj_close of exactly 0.00 must not rank as the
    window's all-time low in price_percentile_1y/5y (2026-07-24 audit --
    same masking bug as compute_price_features' ma_20/drawdown/rsi_14)."""
    df = _advanced_features_fixture(100)
    df.loc[70, "adj_close"] = 0.0  # otherwise-monotonic increasing series

    result = compute_advanced_features(df)

    assert pd.isna(result.iloc[70]["price_percentile_1y"]), \
        "price_percentile_1y should be NaN on the masked (adj_close<=0) row"
    assert pd.isna(result.iloc[70]["price_percentile_5y"]), \
        "price_percentile_5y should be NaN on the masked (adj_close<=0) row"
    # every other row's percentile must still be > 0 -- a raw 0 in the window
    # would previously rank as the minimum, pinning percentile toward 0 for
    # every subsequent row that still has it in its rolling window.
    others = result.drop(index=70)
    assert (others["price_percentile_1y"].dropna() > 0).all()
    assert (others["price_percentile_5y"].dropna() > 0).all()


def test_turnover_ratio() -> None:
    """turnover_ratio = volume / shares_outstanding -- % of the float traded,
    lives in compute_advanced_features (not compute_price_features) since
    shares_outstanding is a fundamentals column."""
    df = _advanced_features_fixture(2)
    df["volume"] = [50_000.0, 250_000.0]
    df["shares_outstanding"] = [1_000_000.0, 1_000_000.0]

    result = compute_advanced_features(df)

    assert approx(result.iloc[0]["turnover_ratio"], 0.05)
    assert approx(result.iloc[1]["turnover_ratio"], 0.25)


def test_amihud_illiquidity() -> None:
    """amihud_illiquidity = |log_return| / traded_amount -- price impact per
    unit of REAL currency traded, distinct from volume_ratio_20d (which only
    flags unusual volume, not price sensitivity to volume). Uses the raw
    traded_amount column (real historical currency), not volume*adj_close --
    adj_close is discounted backward by every dividend/split since, which
    would understate true traded currency in deep history and inflate this
    feature with a secular drift unrelated to actual liquidity
    (2026-07-23 audit)."""
    df = pd.DataFrame({
        "ticker": ["A"] * 3,
        "trade_date": pd.date_range("2026-01-01", periods=3),
        "adj_close": [100.0, 110.0, 108.0],
        "adj_high": [100.0, 110.0, 108.0],
        "adj_low": [100.0, 110.0, 108.0],
        "adj_open": [100.0, 110.0, 108.0],
        "volume": [1_000.0, 2_000.0, 500.0], "volume_adjusted": [1_000.0, 2_000.0, 500.0],
        "traded_amount": [100_000.0, 219_780.0, 54_200.0],
    })
    result = compute_price_features(df)

    # Row 0: no prior close -> log_return NaN -> amihud NaN
    assert pd.isna(result.iloc[0]["amihud_illiquidity"])

    # Row 1: |log(110/100)| / traded_amount[1]
    expected1 = abs(np.log(110.0 / 100.0)) / 219_780.0
    assert approx(result.iloc[1]["amihud_illiquidity"], expected1, tol=1e-9)

    # Row 2: same formula, independent numbers (different sign/magnitude move,
    # different traded_amount) -- proves the formula isn't accidentally right
    # only for row 1's specific inputs
    expected2 = abs(np.log(108.0 / 110.0)) / 54_200.0
    assert approx(result.iloc[2]["amihud_illiquidity"], expected2, tol=1e-9)
