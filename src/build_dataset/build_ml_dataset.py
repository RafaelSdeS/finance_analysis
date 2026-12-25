"""
build_ml_dataset.py — builds data/processed/ml_dataset.parquet, one row per (ticker, trade_date):
daily prices, the latest fundamentals public on that date, and company info.

Only the call order lives here; each stage is a sibling module.

    python -m src.build_dataset.build_ml_dataset
"""

from functools import partial

import pandas as pd
import pyarrow.parquet as pq

from . import memory, terminal_events
from .chunked import compute_features_chunked
from .console import banner
from .continuity import apply_ticker_continuity
from .cross_sectional import BENCHMARK_COLS
from .features import compute_fundamental_features, compute_price_features, fill_missing_cagr
from .loaders import load_company_info, load_dividends, load_fundamentals, load_prices
from .manifest import sync_dataset_version, write_manifest, write_split_config
from .merge import MergeBatcher, merge_company_info
from .paths import FROZEN_SPLIT_PATH, OUTPUT_PATH, PRICES_DIR
from .quality_filters import (
    attach_filing_dates,
    drop_orphan_prefix_rows,
    drop_rows_before_floor,
    filter_excessive_filing_lag,
    filter_tickers_with_no_fundamentals,
)
from .repair import repair_isolated_adj_close_glitches, repair_unadjusted_splits

# IBOV-proxy ETF: the market series for beta_1y/momentum_vs_market_*. Not a company, so it never
# becomes a row of the dataset.
BENCHMARK_TICKER = "BOVA11"


# =============================================================================
# MAIN
# =============================================================================

def main():

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Size the batches to the memory that is free, and cap the process (see memory.py).
    chunk_size = memory.report("BR build", memory.BR_BYTES_PER_TICKER,
                               memory.BR_BASELINE_BYTES)

    prices       = load_prices()
    prices, ended_before_floor = drop_rows_before_floor(prices)
    fundamentals = load_fundamentals()
    # Order matters: rows of a recycled ticker code go first; splits are repaired under each
    # company's original name; only then are renamed legs spliced together.
    prices       = drop_orphan_prefix_rows(prices)
    prices       = repair_unadjusted_splits(prices)
    prices       = repair_isolated_adj_close_glitches(prices)
    prices, fundamentals = apply_ticker_continuity(prices, fundamentals)

    # Before the coverage filter, which drops BOVA11 for having no fundamentals.
    benchmark_prices = prices[prices["ticker"] == BENCHMARK_TICKER].copy()
    if benchmark_prices.empty:
        raise ValueError(
            f"{BENCHMARK_TICKER} not found in prices -- required as the market "
            f"benchmark for beta_1y/momentum_vs_market_* (cross_sectional.py)"
        )
    benchmark = compute_price_features(benchmark_prices)[BENCHMARK_COLS]

    prices, dropped_no_fundamentals = filter_tickers_with_no_fundamentals(prices, fundamentals)
    dropped_no_fundamentals["ended_before_floor"] = ended_before_floor
    fundamentals = compute_fundamental_features(fundamentals)
    fundamentals = fill_missing_cagr(fundamentals)
    company_info = load_company_info()
    dividends    = load_dividends()

    fundamentals = attach_filing_dates(fundamentals, company_info)
    fundamentals = filter_excessive_filing_lag(fundamentals)

    # Merges run per ticker batch, because their output is far wider than their inputs. The
    # batches are sliced from memory, not from disk as in the US build: the repair and splice
    # steps above need every ticker at once.
    tickers = prices["ticker"].unique()
    batch_fn = MergeBatcher(
        # Default args, not a closure: the `del` below would leave a closed-over name unbound.
        load_batch=lambda bt, p=prices, f=fundamentals: (
            p[p["ticker"].isin(bt)], f[f["ticker"].isin(bt)]
        ),
        company_info=company_info,
        dividends=dividends,
        # The whole dataset's last date: the status rules ask "did it trade recently?", and a
        # batch of long-dead tickers would answer relative to itself.
        company_info_fn=partial(merge_company_info, dataset_end=prices["trade_date"].max()),
    )
    # batch_fn still holds the frames, until release() after Pass 1
    del prices, fundamentals, company_info

    compute_features_chunked(tickers, batch_fn, dividends, benchmark, OUTPUT_PATH, chunk_size=chunk_size)
    del batch_fn

    banner("WRITING MANIFEST & CONFIG")

    # Read back column by column rather than loading the whole dataset.
    manifest = write_manifest(raw_dir=PRICES_DIR.parent, dropped_no_fundamentals=dropped_no_fundamentals)
    write_split_config(pd.read_parquet(OUTPUT_PATH, columns=["trade_date"]), manifest["built_at"],
                       frozen_path=FROZEN_SPLIT_PATH)

    # Part of the build, not a separate step: forward_excess_return() treats a missing
    # file as "no ticker ever died" instead of failing.
    terminal_events.main()
    sync_dataset_version(manifest)

    print(f"Saved to: {OUTPUT_PATH}")

    banner("FINAL DATASET SUMMARY")
    pf = pq.ParquetFile(OUTPUT_PATH)
    print(f"Rows: {pf.metadata.num_rows}")
    print(f"Columns: {len(pf.schema_arrow.names)}")
    print()
    print("Columns:")
    for col in pf.schema_arrow.names:
        print(f"  {col}")


if __name__ == "__main__":
    main()
