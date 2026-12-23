"""quality_filters.py — coverage and filing-lag gates, and the date each filing became public."""

import numpy as np
import pandas as pd

from .paths import FILING_DATES_PATH

# Tickers with fewer price rows than this carry no usable history
MIN_PRICE_ROWS = 10

# Tickers whose raw price feed can't be repaired, with the reason. ARND3/PORT3 and ATOM3/MBLY3/
# LVTC3 are distinct companies sharing one price series, and no source says whose it is.
QUARANTINED_TICKERS = {
    "WDCN3": "raw close alternates between two price bases (~6x apart) hundreds of times; "
             "not a split, so there is no factor to repair with",
    "CAMB4": "price data ends 2019-12-20; the source kept reporting stale fundamentals",
    "LLIS3": "price data ends 2023-02-08; the source kept reporting stale fundamentals",
    "CCTY3": "price feed is a copy of CCRO3's stub after its rename, in every source checked",
    "BAHI3": "price file is a copy of CGRA3's, a different company; CGRA3's dividends fit the "
             "series, so BAHI3 is the wrong one",
    "CGRA3": "raw close alternates between two price bases (~4.4x apart) hundreds of times, "
             "like WDCN3",
    "ATOM3": "price file is a copy of MBLY3/LVTC3's; the real owner is unknown",
    "MBLY3": "price file is a copy of ATOM3/LVTC3's; the real owner is unknown",
    "LVTC3": "price file is a copy of ATOM3/MBLY3's; the real owner is unknown",
    "ARND3": "price file is a copy of PORT3's; the real owner is unknown",
    "PORT3": "price file is a copy of ARND3's; the real owner is unknown",
    # Same company under two codes over the same dates: with no cutover there is nothing to
    # splice, and keeping both would count the company twice.
    "ALSO3": "alias of ALOS3 (same CNPJ, same dates), which is the current listing",
    "MEGA3": "alias of SRNA3 (same CNPJ, same dates), which is the current listing",
}

# Tickers whose earliest rows belong to an unrelated earlier holder of a recycled B3 code. Each
# entry was verified by hand: many healthy tickers also have long internal gaps, so a gap alone
# proves nothing.
ORPHAN_PREFIX_TICKERS = {
    "BRDT3": {  # -> VBBR3 via ticker_continuity.json
        "drop_before": "2003-06-01",
        "reason": "a handful of trades in 2001-2003 by an earlier holder of the code; Vibra "
                  "was a Petrobras subsidiary with no listing before its December 2017 IPO",
    },
}


def drop_orphan_prefix_rows(prices):
    """Drop the rows in ORPHAN_PREFIX_TICKERS. Must run before apply_ticker_continuity(), which
    computes splice boundaries from first trade dates."""
    for ticker, info in ORPHAN_PREFIX_TICKERS.items():
        mask = (prices["ticker"] == ticker) & (prices["trade_date"] < pd.Timestamp(info["drop_before"]))
        n = int(mask.sum())
        if n:
            print(f"Dropping {n} orphan-prefix row(s) for {ticker} (before {info['drop_before']}): "
                  f"{info['reason']}")
            prices = prices[~mask]
    return prices

# BR prices before this can't be trusted or repaired: B3 quoted many stocks per lot of 1,000 and
# Yahoo mixes both bases, which fakes 100x daily moves. CVM fundamentals only start in 2010-12.
BR_PRICE_FLOOR = pd.Timestamp("2010-01-01")


def drop_rows_before_floor(prices, floor=BR_PRICE_FLOOR):
    """(prices from `floor` on, tickers left without any row). Must run before any feature: one
    fake peak would stay in `drawdown` forever."""
    kept = prices[prices["trade_date"] >= floor]
    gone = sorted(set(prices["ticker"]) - set(kept["ticker"]))
    print(f"Dropping {len(prices) - len(kept)} price rows before {floor.date()}; "
          f"{len(gone)} tickers ended before it")
    return kept, gone


# Tickers that have no fundamentals for a known reason, such as not being a company.
KNOWN_NO_FUNDAMENTALS = {
    "BOVA11": "benchmark ETF (IBOV proxy), not an operating company — fundamentals not applicable",
}

# Last traded longer ago than this before the dataset's end: delisted or renamed, not a gap.
STALE_TICKER_DAYS = 730


def _ticker_root(ticker: str) -> str:
    """Strip the trailing share-class digits (PETR4 -> PETR, ALUP11 -> ALUP)."""
    return ticker.rstrip("0123456789")


def filter_tickers_with_no_fundamentals(prices, fundamentals, known_no_fundamentals=None):
    """Drop tickers with no fundamentals at all; sparse ones stay. Returns (prices, report): the
    report says why each ticker was dropped and goes into the manifest, because this is a source
    of survivorship bias."""
    if known_no_fundamentals is None:
        known_no_fundamentals = KNOWN_NO_FUNDAMENTALS

    print()
    print("=" * 80)
    print("FUNDAMENTAL COVERAGE CHECK")
    print("=" * 80)

    dropped_report = {
        "quarantined": {}, "known_non_company": {}, "delisted_stale": [],
        "redundant_sibling": {}, "gap_unexplained": [], "too_short_history": [],
    }

    quarantined = set(QUARANTINED_TICKERS) & set(prices["ticker"].unique())
    for t in sorted(quarantined):
        print(f"QUARANTINED {t}: {QUARANTINED_TICKERS[t]}")
        dropped_report["quarantined"][t] = QUARANTINED_TICKERS[t]
    prices = prices[~prices["ticker"].isin(quarantined)]

    tickers_with_prices = set(prices["ticker"].unique())
    tickers_with_fundamentals = set(fundamentals["ticker"].unique())

    missing = tickers_with_prices - tickers_with_fundamentals
    covered = tickers_with_prices & tickers_with_fundamentals

    if missing:
        last_trade = prices.groupby("ticker")["trade_date"].max()
        dataset_max_date = prices["trade_date"].max()
        covered_roots = {_ticker_root(t): t for t in covered}

        known, dead, redundant, gap = [], [], [], []
        for t in sorted(missing):
            if t in known_no_fundamentals:
                known.append(t)
            elif (dataset_max_date - last_trade[t]).days > STALE_TICKER_DAYS:
                dead.append(t)
            elif _ticker_root(t) in covered_roots:
                redundant.append((t, covered_roots[_ticker_root(t)]))
            else:
                gap.append(t)

        print(f"EXCLUDED (no fundamentals): {len(missing)} tickers — safe to exclude "
              f"unless flagged as a GAP below")
        if known:
            print(f"  known non-company ({len(known)}):")
            for t in known:
                print(f"    {t}: {known_no_fundamentals[t]}")
                dropped_report["known_non_company"][t] = known_no_fundamentals[t]
        if dead:
            print(f"  delisted/renamed, last traded >{STALE_TICKER_DAYS}d before dataset end "
                  f"({len(dead)}): {dead}")
            dropped_report["delisted_stale"] = dead
        if redundant:
            print(f"  redundant, company already covered via sibling ticker ({len(redundant)}):")
            for t, sib in redundant:
                print(f"    {t} -> {sib}")
                dropped_report["redundant_sibling"][t] = sib
        if gap:
            print(f"  ⚠ GAP — recent price data but zero fundamentals anywhere, "
                  f"needs investigation ({len(gap)}): {gap}")
            dropped_report["gap_unexplained"] = gap
        prices = prices[prices["ticker"].isin(covered)]

    # Drop tickers with almost no price history — nothing to learn from them
    row_counts = prices.groupby("ticker").size()
    too_short = set(row_counts[row_counts < MIN_PRICE_ROWS].index)
    if too_short:
        print(f"EXCLUDED (< {MIN_PRICE_ROWS} price rows): {sorted(too_short)}")
        prices = prices[~prices["ticker"].isin(too_short)]
        covered -= too_short
        dropped_report["too_short_history"] = sorted(too_short)

    print(f"Tickers retained: {sorted(covered)}")
    print(f"Price rows after filter: {len(prices)}")

    return prices, dropped_report


# `reference_date` is the fiscal quarter-end, not the publication date. Real dates (CVM's
# DT_RECEB) come from cvm/filing_dates.py; these statutory deadlines cover missing quarters.
FILING_LAG_DAYS_QUARTERLY = 45
FILING_LAG_DAYS_ANNUAL = 90

# Fundamentals filed later than this are dropped (~2% of filings)
MAX_ACCEPTABLE_FILING_LAG_DAYS = 180


def _statutory_available_date(reference_dates):
    """Quarter-end + statutory CVM filing deadline."""
    lag_days = np.where(
        reference_dates.dt.month == 12,
        FILING_LAG_DAYS_ANNUAL,
        FILING_LAG_DAYS_QUARTERLY,
    )
    return reference_dates + pd.to_timedelta(lag_days, unit="D")


def attach_filing_dates(fundamentals, company_info):
    """Set fundamentals_available_date to CVM's receipt date, or the statutory deadline where the
    register lacks the quarter. The deadline alone leaks data: ~9% of companies file late."""
    print()
    print("=" * 80)
    print("ATTACHING FILING DATES (CVM DT_RECEB)")
    print("=" * 80)

    fundamentals = fundamentals.copy()

    if not FILING_DATES_PATH.exists():
        print("filing_dates.parquet missing — statutory deadlines only "
              "(run: python -m src.data_collection.br.pipeline --mode update --steps filing_dates)")
        fundamentals["fundamentals_available_date"] = (
            _statutory_available_date(fundamentals["reference_date"])
        )
        fundamentals["filing_lag_days"] = np.nan
        return fundamentals

    # a quarter can appear in both ITR and DFP registers — one row per
    # (cnpj, quarter), earliest receipt, or the merge would duplicate rows
    filings = (
        pd.read_parquet(FILING_DATES_PATH)
        .groupby(["cnpj", "reference_date"], as_index=False)["received_date"].min()
        .rename(columns={"cnpj": "_cnpj"})
    )
    cnpj_map = company_info.assign(
        cnpj=company_info["cnpj"].str.replace(r"\D", "", regex=True)
    ).set_index("ticker")["cnpj"]

    fundamentals["_cnpj"] = fundamentals["ticker"].map(cnpj_map)
    fundamentals = fundamentals.merge(filings, on=["_cnpj", "reference_date"], how="left")

    # a filing can't precede its own quarter-end; treat such rows as unknown
    bad = fundamentals["received_date"] < fundamentals["reference_date"]
    fundamentals.loc[bad, "received_date"] = pd.NaT

    n_real = int(fundamentals["received_date"].notna().sum())
    print(f"Real filing dates: {n_real}/{len(fundamentals)} quarters "
          f"({100 * n_real / len(fundamentals):.1f}%), statutory fallback for the rest")

    fundamentals["fundamentals_available_date"] = fundamentals["received_date"].fillna(
        _statutory_available_date(fundamentals["reference_date"])
    )

    fundamentals["filing_lag_days"] = (fundamentals["received_date"] - fundamentals["reference_date"]).dt.days

    return fundamentals.drop(columns=["_cnpj", "received_date"])


def filter_excessive_filing_lag(fundamentals, max_lag_days=MAX_ACCEPTABLE_FILING_LAG_DAYS):
    """Drop fundamentals filed more than max_lag_days after quarter-end."""
    print()
    print("=" * 80)
    print(f"FILTERING EXCESSIVE FILING LAGS (> {max_lag_days} days)")
    print("=" * 80)

    before = len(fundamentals)

    # NaN lag means no real date is known, not a late filing: keep those rows
    excessive = fundamentals["filing_lag_days"].notna() & (fundamentals["filing_lag_days"] > max_lag_days)
    n_dropped = excessive.sum()

    if n_dropped > 0:
        dropped_lags = fundamentals.loc[excessive, "filing_lag_days"]
        lag_min = dropped_lags.min()
        lag_max = dropped_lags.max()
        pct_dropped = 100 * n_dropped / before

        fundamentals = fundamentals[~excessive].copy()
        print(f"Dropped {n_dropped} rows ({pct_dropped:.1f}%) with filing lag > {max_lag_days} days")
        print(f"  Lag range of dropped rows: {lag_min:.0f}–{lag_max:.0f} days")
    else:
        print(f"No rows exceeded {max_lag_days}-day lag threshold")

    print(f"Rows retained: {len(fundamentals)}")

    return fundamentals
