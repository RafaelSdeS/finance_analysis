"""
build_us_dataset.py — US analogue of build_ml_dataset.py.

Holds only what is specific to the US: sector mapping, macro, daily valuation, the universe
gate and main()'s call order. Every other stage is reused from the BR modules. Rationale and
measurements: docs/US_DATASET_BUILD_PLAN.md.

BR stages deliberately skipped:
  - repair_unadjusted_splits / apply_ticker_continuity: no US corporate-events file or
    continuity map to drive them.
  - attach_filing_dates / filter_excessive_filing_lag: US fundamentals already carry SEC's
    real filing date, and BR's 180-day gate would delete 27.7% of valid US rows.

Usage:
    python -m src.build_dataset.build_us_dataset
"""

import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data_collection.sec.crosswalk import CROSSWALK_PATH as SEC_CROSSWALK_PATH
from src.data_collection.sec.universe import ROSTER_PATH as SEC_ROSTER_PATH
from src.data_collection.sec.universe import compute_coverage

from . import memory
from .chunked import compute_features_chunked
from .cross_sectional import BENCHMARK_COLS
from .features import (
    _safe_ratio,
    compute_fundamental_features,
    compute_price_features,
    fill_missing_cagr,
)
from .loaders import load_dividends, load_fundamentals, load_prices
from .manifest import write_manifest, write_split_config
from .merge import MergeBatcher
from .paths import (
    US_COMPANY_INFO_PATH,
    US_DIVIDENDS_DIR,
    US_FUNDAMENTALS_DIR,
    US_MACRO_DIR,
    US_OUTPUT_PATH,
    US_PRICES_DIR,
    US_SPLIT_CONFIG_PATH,
)
from .quality_filters import drop_orphan_prefix_rows, filter_tickers_with_no_fundamentals

# US equivalent of BOVA11. It has no fundamentals, so it is captured before the coverage filter.
BENCHMARK_TICKER = "SPY"

KNOWN_NO_FUNDAMENTALS_US = {
    "SPY": "benchmark ETF (S&P 500 proxy), not an operating company — fundamentals not applicable",
}

# Universe gate, from each ticker's full price history, so a formerly liquid delisted name
# still qualifies. NOT point-in-time: it uses lifetime medians, like build_top50_universe.py.
MIN_PRICE_ROWS = 250
MIN_MEDIAN_CLOSE = 1.0
MIN_MEDIAN_DOLLAR_VOLUME = 1_000_000

# Preferreds, ETNs and baby bonds map to their issuer's CIK and would inherit the COMMON
# stock's fundamentals against their own unrelated price. "-P<letters>" is SEC's preferred
# suffix; NON_COMMON_US lists the ones that don't follow it. Dual-class common stock (BRK-A/
# BRK-B, BF-A/BF-B) is real equity and stays.
_PREFERRED_RE = re.compile(r"-P[A-Z]*$")
NON_COMMON_US = {"AMJB", "SOJD", "SOJE", "SOJF"}


def _is_non_common(ticker: str) -> bool:
    return bool(_PREFERRED_RE.search(ticker)) or ticker in NON_COMMON_US


# =============================================================================
# SECTOR (SIC DIVISION)
# =============================================================================

# SIC division ranges (inclusive). sic_description has ~400 values, so most per-(date, sector)
# groups would hold a single company; it is kept as its own column.
SIC_DIVISIONS = [
    (100, 999, "Agriculture, Forestry, Fishing"),
    (1000, 1499, "Mining"),
    (1500, 1799, "Construction"),
    (1800, 1999, "Not Used"),
    (2000, 3999, "Manufacturing"),
    (4000, 4999, "Transportation, Communications, Electric, Gas, Sanitary"),
    (5000, 5199, "Wholesale Trade"),
    (5200, 5999, "Retail Trade"),
    (6000, 6799, "Finance, Insurance, Real Estate"),
    (7000, 8999, "Services"),
    (9100, 9999, "Public Administration"),
]


def sic_to_sector(sic: pd.Series) -> pd.Series:
    """Map a numeric SIC code to its coarse division name; NaN/unmatched -> NaN."""
    sic = pd.to_numeric(sic, errors="coerce")
    sector = pd.Series(np.nan, index=sic.index, dtype=object)
    for lo, hi, name in SIC_DIVISIONS:
        sector = sector.where(~sic.between(lo, hi), name)
    return sector


# =============================================================================
# COMPANY INFO
# =============================================================================

def merge_company_info_us(df, company_info):
    """Join ticker -> sic/sic_description/sector. BR's sibling fill, crosswalk fallback and
    status inference have no US counterpart."""

    print()
    print("=" * 80)
    print("ADDING US COMPANY INFO")
    print("=" * 80)

    # `cik` already came with the fundamentals row (the CIK the filing was made under); drop
    # this copy so pandas doesn't create cik_x/cik_y.
    info = company_info.copy()
    info["sector"] = sic_to_sector(info["sic"])
    # Tickers per CIK. After the gate drops non-common classes, a count above 1 means genuine
    # dual-class stock. Computed on the full roster, not only the gated universe.
    info["cik_ticker_count"] = info.groupby("cik")["ticker"].transform("nunique")
    info = info.drop(columns=["cik"])

    merged = df.merge(info, on="ticker", how="left")
    print(f"Company info merged for {merged['ticker'].nunique()} tickers "
          f"({merged['sector'].isna().sum()} rows with no sector, null/unmapped SIC)")
    return merged


# =============================================================================
# MACRO (RISK-FREE RATE + INFLATION)
# =============================================================================

# CPI is published ~2 weeks after month-end; the shift keeps the merge from leaking a future
# reading.
CPI_PUBLICATION_LAG_DAYS = 15
TRADING_DAYS_PER_MONTH = 21

RISK_FREE_TREND_LOOKBACK_DAYS = 20


def merge_macro_us(dataset):
    """US analogue of merge.merge_macro(). Emits columns named `selic`/`ipca` so the shared
    feature code works unchanged. There is no US `cdi`.

    selic <- DTB3 (3-month T-bill), annualized % converted to a daily rate like BR's selic
    ipca  <- CPIAUCSL index, as month-over-month % change, shifted by the publication lag
    """

    print()
    print("=" * 80)
    print("ADDING US MACRO SERIES (RISK-FREE RATE, INFLATION)")
    print("=" * 80)

    rf = pd.read_parquet(US_MACRO_DIR / "risk_free_3m.parquet")[["reference_date", "risk_free_3m"]]
    rf = rf.sort_values("reference_date").copy()
    rf["selic"] = ((1 + rf["risk_free_3m"] / 100) ** (1 / 252) - 1) * 100
    rf["selic_trend_20d"] = rf["selic"] - rf["selic"].shift(RISK_FREE_TREND_LOOKBACK_DAYS)
    rf = rf.drop(columns=["risk_free_3m"])

    cpi = pd.read_parquet(US_MACRO_DIR / "cpi_sa.parquet")[["reference_date", "cpi_sa"]]
    cpi = cpi.sort_values("reference_date").copy()
    cpi["ipca"] = cpi["cpi_sa"].pct_change(fill_method=None) * 100
    cpi["ipca_daily_equiv"] = (
        (1 + cpi["ipca"] / 100) ** (1 / TRADING_DAYS_PER_MONTH) - 1
    ) * 100
    # month M's CPI comes out around the middle of month M+1
    cpi["reference_date"] = cpi["reference_date"] + pd.DateOffset(months=1) + pd.Timedelta(days=CPI_PUBLICATION_LAG_DAYS)
    cpi = cpi.drop(columns=["cpi_sa"])

    macro = rf.merge(cpi, on="reference_date", how="outer")
    macro = macro.sort_values("reference_date").ffill().rename(columns={"reference_date": "macro_date"})

    dataset = dataset.sort_values("trade_date")
    merged = pd.merge_asof(
        dataset, macro, left_on="trade_date", right_on="macro_date", direction="backward",
    )
    del dataset
    del merged["macro_date"]

    return merged.sort_values(["ticker", "trade_date"], ignore_index=True)


# =============================================================================
# DAILY VALUATION RATIOS (computed fresh, not re-anchored)
# =============================================================================

def compute_valuation_daily_us(df):
    """US analogue of features.recompute_valuation_daily(). BR rescales a vendor ratio from the
    filing-date close; SEC data has no price to rescale from, so ratios are computed directly
    from each day's close (which also avoids BR's mid-quarter split skew).

    EBITDA isn't collected (no D&A concept mapped), so every EBITDA-based column stays NaN.
    """

    print()
    print("=" * 80)
    print("COMPUTING US DAILY VALUATION RATIOS")
    print("=" * 80)

    df["market_cap"] = df["close"] * df["shares_outstanding"]

    df["pl"] = _safe_ratio(df["market_cap"], df["net_income"])
    df["pvp"] = _safe_ratio(df["market_cap"], df["equity"])
    df["p_sr"] = _safe_ratio(df["market_cap"], df["net_revenue"])
    df["p_assets"] = _safe_ratio(df["market_cap"], df["total_assets"])
    df["p_ebit"] = _safe_ratio(df["market_cap"], df["ebit"])
    df["book_to_market"] = _safe_ratio(df["equity"], df["market_cap"])

    ev = df["market_cap"] + df["net_debt"]
    df["ev_ebit"] = _safe_ratio(ev, df["ebit"])

    df["has_fundamentals"] = df["reference_date"].notna().astype(float)

    print(f"Daily valuation ratios computed for {len(df)} rows")
    return df


# =============================================================================
# UNIVERSE GATE
# =============================================================================

def _qualifying_tickers(stats, min_rows, min_median_close, min_median_dollar_volume):
    """stats: one row per ticker with n/med_close/med_dv."""
    qualifies = (
        (stats["n"] >= min_rows)
        & (stats["med_close"] >= min_median_close)
        & (stats["med_dv"] >= min_median_dollar_volume)
    )
    return set(stats.index[qualifies])


def _load_batch_from_disk(batch_tickers):
    """Read this batch's price and fundamentals files and run the per-ticker fundamentals
    stages. Loading the whole gated universe first would cost 5.5GB before any feature. No
    extra I/O, since there is one file per ticker, and same result, since both stages group by
    ticker.
    """
    p = load_prices(dir=US_PRICES_DIR, tickers=batch_tickers, quiet=True)
    p = drop_orphan_prefix_rows(p)  # no-op for US tickers, kept for parity

    f = load_fundamentals(dir=US_FUNDAMENTALS_DIR, tickers=batch_tickers,
                          optimize_dtypes=True, quiet=True)
    # net_margin: US gross_margin is ~94% null (filers rarely tag COGS separately)
    f = compute_fundamental_features(f, margin_col="net_margin")
    # US fiscal year ends vary and there is no reliable column for them (see cagr_handler)
    f = fill_missing_cagr(f, anchor_month=None)
    return p, f


def make_merge_batch_fn(company_info, dividends, load_batch=_load_batch_from_disk):
    """A MergeBatcher bound to the US merges (see its docstring for why merges are batched).
    company_info and dividends are small enough to stay in memory. No `dataset_end` is needed:
    merge_company_info_us infers no status.
    """
    return MergeBatcher(load_batch, company_info, dividends,
                        company_info_fn=merge_company_info_us,
                        macro_fn=merge_macro_us)


def fundamentals_ticker_index(dir):
    """Tickers with at least one row of fundamentals on disk, from parquet footers. Stands in
    for the full table in filter_tickers_with_no_fundamentals, which only reads the tickers."""
    tickers = [f.stem for f in sorted(dir.glob("*.parquet"))
               if pq.ParquetFile(f).metadata.num_rows > 0]
    return pd.DataFrame({"ticker": tickers})


def build_universe_gate_from_files(dir, min_rows=MIN_PRICE_ROWS, min_median_close=MIN_MEDIAN_CLOSE,
                                    min_median_dollar_volume=MIN_MEDIAN_DOLLAR_VOLUME):
    """Set of tickers passing the gate, from a per-file scan of close/volume. Loading the full
    universe just to filter it peaks at ~16GB."""
    print()
    print("=" * 80)
    print("US UNIVERSE GATE (per-file scan)")
    print("=" * 80)

    rows = []
    for file in sorted(dir.glob("*.parquet")):
        d = pd.read_parquet(file, columns=["close", "volume"])
        dv = d["close"] * d["volume"]
        rows.append({"ticker": file.stem, "n": len(d),
                      "med_close": d["close"].median(), "med_dv": dv.median()})
    stats = pd.DataFrame(rows).set_index("ticker")

    tickers = _qualifying_tickers(stats, min_rows, min_median_close, min_median_dollar_volume)
    print(f"Universe gate: {len(tickers)}/{len(stats)} tickers qualify "
          f"(n>={min_rows}, med_close>=${min_median_close}, med_dollar_volume>=${min_median_dollar_volume:,.0f})")
    return tickers


# =============================================================================
# MAIN
# =============================================================================

def main():

    US_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Size the build to the memory that is free, and cap the process (see memory.py).
    chunk_size = memory.report("US build", memory.US_BYTES_PER_TICKER,
                               memory.US_BASELINE_BYTES)

    universe = build_universe_gate_from_files(US_PRICES_DIR)
    n_before = len(universe)
    universe = {t for t in universe if not _is_non_common(t)}
    print(f"Dropped {n_before - len(universe)} non-common share class(es) "
          f"(preferred/ETN/baby-bond) from the universe gate")

    benchmark_prices = load_prices(dir=US_PRICES_DIR, tickers={BENCHMARK_TICKER}, quiet=True)
    if benchmark_prices.empty:
        raise ValueError(f"{BENCHMARK_TICKER} not found in prices -- required as the "
                          f"market benchmark for beta_1y/momentum_vs_market_*")
    benchmark = compute_price_features(benchmark_prices)[BENCHMARK_COLS]
    del benchmark_prices

    # The final ticker list only needs two columns. The all-NaN-OHLC row drop can't run on
    # this projection, so a count may be a few rows high; the gate above already applied the
    # same threshold to the real data.
    price_keys = load_prices(dir=US_PRICES_DIR, tickers=universe | {BENCHMARK_TICKER},
                              columns=["ticker", "trade_date"], quiet=True)
    price_keys = drop_orphan_prefix_rows(price_keys)
    price_keys, dropped_no_fundamentals = filter_tickers_with_no_fundamentals(
        price_keys, fundamentals_ticker_index(US_FUNDAMENTALS_DIR),
        known_no_fundamentals=KNOWN_NO_FUNDAMENTALS_US,
    )
    tickers = sorted(price_keys["ticker"].unique())
    del price_keys

    company_info = pd.read_parquet(US_COMPANY_INFO_PATH)
    dividends = load_dividends(dir=US_DIVIDENDS_DIR)

    # Load and merge happen per batch in Pass 1; release() then drops what the batcher holds.
    batch_fn = make_merge_batch_fn(company_info, dividends)
    del company_info

    compute_features_chunked(tickers, batch_fn, dividends, benchmark, US_OUTPUT_PATH,
                              chunk_size=chunk_size, valuation_fn=compute_valuation_daily_us)
    del dividends

    print()
    print("=" * 80)
    print("WRITING US MANIFEST & SPLIT CONFIG")
    print("=" * 80)

    # Share of each year's active 10-K/10-Q filers that is priced in this build. Optional:
    # skipped when the roster or crosswalk wasn't collected.
    survivorship_coverage = None
    if SEC_ROSTER_PATH.exists() and SEC_CROSSWALK_PATH.exists():
        roster = pd.read_parquet(SEC_ROSTER_PATH)
        crosswalk = pd.read_parquet(SEC_CROSSWALK_PATH)
        survivorship_coverage = compute_coverage(roster, crosswalk, price_dir=US_PRICES_DIR)
        print(f"Survivorship coverage: {len(survivorship_coverage)} years measured "
              f"(median {survivorship_coverage['coverage'].median():.1%} of each year's "
              f"actively-reporting roster is priced in this build -- lower bound, see "
              f"sec.universe.compute_coverage's docstring)")
    else:
        print("Survivorship roster/crosswalk not on disk -- skipping coverage measurement "
              "(python -m src.data_collection.sec.universe / sec.crosswalk.build_crosswalk_tier1)")

    # Streamed from disk: reading the full US panel back takes ~20GB.
    manifest = write_manifest(
        dropped_no_fundamentals=dropped_no_fundamentals,
        survivorship_coverage=survivorship_coverage,
        output_path=US_OUTPUT_PATH,
        parquet_path=US_OUTPUT_PATH,
    )
    write_split_config(pd.read_parquet(US_OUTPUT_PATH, columns=["trade_date"]), path=US_SPLIT_CONFIG_PATH)

    print(f"Saved to: {US_OUTPUT_PATH}")
    print(f"Rows: {manifest['rows']}  Columns: {len(manifest['columns'])}")


if __name__ == "__main__":
    main()
