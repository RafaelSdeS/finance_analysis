"""loaders.py — read the four raw sources (prices, fundamentals, company info,
dividends) off disk into concatenated DataFrames."""

import pandas as pd

from .paths import COMPANY_INFO_PATH, DIVIDENDS_DIR, FUNDAMENTALS_DIR, PRICES_DIR

# Columns the fundamentals API doesn't actually populate
FUNDAMENTALS_NULL_COLS = [
    "sector",
    "subsector",
    "segment",
    "listing_segment",
    "stock_type",
]

# US-only collection metadata (source files and forms), dropped before the merge widens the
# daily panel. `fds_multiplier` isn't here: it was applied to the values.
FUNDAMENTALS_PROVENANCE_COLS = {
    "item6_filename", "item6_form", "fds_filename", "fds_form",
    "fds_article", "fds_multiplier_explicit", "tenq_filename", "tenq_form",
}


# =============================================================================
# LOAD ALL PRICE FILES
# =============================================================================

def load_prices(dir=None, tickers=None, columns=None, quiet=False):
    # resolved at call time, so tests can monkeypatch PRICES_DIR
    if dir is None:
        dir = PRICES_DIR

    dfs = []
    files = sorted(dir.glob("*.parquet"))
    if tickers is not None:
        files = [f for f in files if f.stem in tickers]
    if not files:
        raise FileNotFoundError(f"no price files in {dir} -- run Stage 1 (src.data_collection) first")

    if not quiet:
        print()
        print("=" * 80)
        print("LOADING PRICES")
        print("=" * 80)

    for file in files:
        if not quiet:
            print(f"Loading: {file.name}")
        df = pd.read_parquet(file, columns=columns)
        df = df.dropna(axis=1, how="all")
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        dfs.append(df)

    prices = pd.concat(dfs, ignore_index=True, sort=False)
    del dfs  # or the peak is two full copies
    prices = prices.sort_values(["ticker", "trade_date"])

    # Phantom row from the source: every OHLC field NaN
    ohlc_cols = [c for c in ("open", "high", "low", "close") if c in prices.columns]
    if ohlc_cols:
        all_nan = prices[ohlc_cols].isna().all(axis=1)
        if all_nan.any():
            if not quiet:
                print(f"Dropping {int(all_nan.sum())} phantom all-NaN OHLC row(s)")
            prices = prices[~all_nan]

    if not quiet:
        print(f"Total price rows: {len(prices)}")

    return prices


# =============================================================================
# LOAD ALL FUNDAMENTALS
# =============================================================================

def load_fundamentals(dir=None, optimize_dtypes=False, tickers=None, quiet=False):
    """optimize_dtypes: numeric columns to float32 and `fundamentals_tier` to category, for the US
    build's memory. `cik` stays exact. BR keeps float64."""
    if dir is None:
        dir = FUNDAMENTALS_DIR

    say = (lambda *a, **k: None) if quiet else print

    dfs = []
    files = sorted(dir.glob("*.parquet"))
    if tickers is not None:
        files = [f for f in files if f.stem in tickers]

    if not quiet:
        print()
        print("=" * 80)
        print("LOADING FUNDAMENTALS")
        print("=" * 80)

    for file in files:
        if not quiet:
            print(f"Loading: {file.name}")
        df = pd.read_parquet(file)
        df = df.dropna(axis=1, how="all")
        # US files have no ticker column (the filename is the ticker) and call the period `end`
        if "ticker" not in df.columns:
            df["ticker"] = file.stem
        if "reference_date" not in df.columns and "end" in df.columns:
            df = df.rename(columns={"end": "reference_date"})
        df["reference_date"] = pd.to_datetime(df["reference_date"])
        dfs.append(df)

    fundamentals = pd.concat(dfs, ignore_index=True, sort=False)
    del dfs

    cols_to_drop = [
        c for c in FUNDAMENTALS_NULL_COLS
        if c in fundamentals.columns
    ]
    if cols_to_drop:
        fundamentals = fundamentals.drop(columns=cols_to_drop)
        say(f"Dropped always-null columns: {cols_to_drop}")

    # company_info has a better one
    if "corporate_name" in fundamentals.columns:
        fundamentals = fundamentals.drop(columns=["corporate_name"])
        say("Dropped redundant 'corporate_name' from fundamentals")

    provenance_cols = [
        c for c in fundamentals.columns
        if c.endswith("_filed") or c in FUNDAMENTALS_PROVENANCE_COLS
    ]
    if provenance_cols:
        fundamentals = fundamentals.drop(columns=provenance_cols)
        say(f"Dropped collection-time provenance columns: {provenance_cols}")

    if optimize_dtypes:
        numeric_cols = fundamentals.select_dtypes(include="number").columns.drop(
            "cik", errors="ignore"
        )
        fundamentals[numeric_cols] = fundamentals[numeric_cols].astype("float32")
        if "fundamentals_tier" in fundamentals.columns:
            fundamentals["fundamentals_tier"] = fundamentals["fundamentals_tier"].astype("category")
        say(f"Downcast {len(numeric_cols)} numeric columns to float32 "
              f"(+ fundamentals_tier to category)")

    fundamentals = fundamentals.sort_values(["ticker", "reference_date"])

    say(f"Total fundamentals rows: {len(fundamentals)}")

    return fundamentals


# =============================================================================
# LOAD COMPANY INFO
# =============================================================================

def load_company_info():

    print()
    print("=" * 80)
    print("LOADING COMPANY INFO")
    print("=" * 80)

    df = pd.read_parquet(COMPANY_INFO_PATH)

    print(f"Company rows: {len(df)}")

    return df


def company_siblings(company_info):
    """cvm_code -> sorted tickers of the same company (PETR3/PETR4). Anything that counts
    companies should group by this, since tickers are share classes."""
    ok = company_info.dropna(subset=["cvm_code", "ticker"])
    ok = ok[ok["cvm_code"].astype(str).str.strip() != ""]
    return {code: sorted(g["ticker"].dropna().unique().tolist())
            for code, g in ok.groupby("cvm_code")}


# =============================================================================
# LOAD DIVIDENDS
# =============================================================================

def load_dividends(dir=None):
    if dir is None:
        dir = DIVIDENDS_DIR

    dfs = []
    files = sorted(dir.glob("*.parquet"))

    print()
    print("=" * 80)
    print("LOADING DIVIDENDS")
    print("=" * 80)

    for file in files:
        print(f"Loading: {file.name}")
        df = pd.read_parquet(file)
        df["ex_date"] = pd.to_datetime(df["ex_date"])
        dfs.append(df)

    dividends = pd.concat(dfs, ignore_index=True)
    dividends = dividends.sort_values(["ticker", "ex_date"])

    # No real per-share dividend comes near this. PDGR3's file has values in the hundreds of
    # millions (vendor error); a threshold also catches the next ticker with the same problem.
    implausible = dividends["value_per_share"].abs() > 1000
    if implausible.any():
        print(f"Dropping {implausible.sum()} dividend rows with implausible "
              f"value_per_share (>1000): {sorted(dividends.loc[implausible, 'ticker'].unique())}")
        dividends = dividends[~implausible]

    print(f"Total dividend rows: {len(dividends)}")

    return dividends
