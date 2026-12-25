"""chunked.py — memory-bounded three-pass feature computation, shared by both builds.

Pass 1: within-ticker features, one ticker-batch at a time, streamed to a temp parquet
        plus a slim projection of the few columns Pass 2 needs.
Pass 2: cross-sectional features, once, on the slim full-universe projection -- they
        compare each stock to the whole market on a date, so a batch would silently
        compare against the wrong universe.
Pass 3: stream the temp file back, attach the cross-sectional columns, clean, write.

The wide frame never exists for more than one batch. One batch is one parquet row group,
so chunk_size trades memory against compression (see memory.MIN_CHUNK).
"""

import os

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import memory
from .clean import clean_dataset
from .console import banner
from .cross_sectional import (
    CROSS_SECTIONAL_INPUT_COLS,
    CROSS_SECTIONAL_OUTPUT_COLS,
    compute_cross_sectional_features,
)
from .features import (
    compute_advanced_features,
    compute_dividend_features,
    compute_history_relative_features,
    compute_macro_features,
    compute_price_features,
    recompute_valuation_daily,
)


def _write_ticker_features(batches, batch_fn, dividends, valuation_fn, tmp_path, slim_path):
    """Pass 1: per-ticker features, batch by batch -> tmp_path (wide) and slim_path."""
    writer = None
    slim_writer = None
    try:
        for batch_idx, batch_tickers in enumerate(batches, 1):
            batch = batch_fn(batch_tickers)
            print(f"Batch {batch_idx}/{len(batches)}: {len(batch_tickers)} tickers, {len(batch)} rows")

            batch = compute_price_features(batch)
            batch = compute_dividend_features(batch, dividends)
            batch = compute_macro_features(batch)
            batch = valuation_fn(batch)
            batch = compute_advanced_features(batch)
            batch = compute_history_relative_features(batch)

            # The slim projection goes to disk too: kept in memory it grows with every batch,
            # and concatenating it at the end doubles that.
            slim_cols = [c for c in CROSS_SECTIONAL_INPUT_COLS if c in batch.columns]
            slim_table = pa.Table.from_pandas(batch[slim_cols], preserve_index=False)
            if slim_writer is None:
                slim_writer = pq.ParquetWriter(slim_path, slim_table.schema)
            else:
                slim_table = slim_table.cast(slim_writer.schema)
            slim_writer.write_table(slim_table)
            del slim_table

            table = pa.Table.from_pandas(batch, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, table.schema)
            else:
                # later batches can promote e.g. an all-NaN int column to float —
                # cast to the schema locked in by batch 1 so row groups stay uniform
                table = table.cast(writer.schema)
            writer.write_table(table)
            del batch, table
            memory.reclaim()
    finally:
        if writer is not None:
            writer.close()
        if slim_writer is not None:
            slim_writer.close()


def _cross_sectional_features(slim_path, benchmark):
    """Pass 2: market/sector-relative features, indexed by (ticker, trade_date)."""
    # Dictionary-encoded, so ticker/sector arrive as `category` instead of ~2GB of strings.
    slim_tbl = pq.read_table(slim_path)
    for name in ("ticker", "sector"):
        if name in slim_tbl.column_names:
            i = slim_tbl.schema.get_field_index(name)
            slim_tbl = slim_tbl.set_column(i, name, slim_tbl.column(name).dictionary_encode())
    slim = slim_tbl.to_pandas()
    del slim_tbl

    # The order must match what the writer expects. Assert instead of re-selecting the columns,
    # which would hold two copies at the memory peak.
    slim = compute_cross_sectional_features(slim, benchmark)
    expected_cols = ["ticker", "trade_date"] + CROSS_SECTIONAL_OUTPUT_COLS
    assert list(slim.columns) == expected_cols, (
        f"cross-sectional output columns drifted from CROSS_SECTIONAL_OUTPUT_COLS:\n"
        f"  got:      {list(slim.columns)}\n  expected: {expected_cols}"
    )
    return slim.set_index(["ticker", "trade_date"])


def _write_final(tmp_path, cross_sectional, output_path):
    """Pass 3: wide batches + cross-sectional columns, cleaned -> output_path. Returns rows.

    Written under another name first: when a row group fails (the memory cap raises by design),
    closing the writer still leaves a readable parquet, holding only the first tickers.
    """
    partial_path = output_path.with_suffix(".partial.parquet")
    pf = pq.ParquetFile(tmp_path)
    total_rows = 0
    writer = None
    try:
        for rg in range(pf.num_row_groups):
            batch = pf.read_row_group(rg).to_pandas()

            # ponytail: assign the 12 columns instead of DataFrame.join, which copies the other ~160.
            aligned = cross_sectional.reindex(
                pd.MultiIndex.from_arrays([batch["ticker"], batch["trade_date"]])
            )
            # A key dtype mismatch would give all-NaN columns, not an error, so check it matched.
            assert aligned.notna().to_numpy().any(), (
                "cross-sectional features matched no rows in this row group"
            )
            for col in aligned.columns:
                batch[col] = aligned[col].to_numpy()
            del aligned
            batch = clean_dataset(batch)

            table = pa.Table.from_pandas(batch, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(partial_path, table.schema)
            else:
                table = table.cast(writer.schema)
            writer.write_table(table)

            total_rows += len(batch)
            print(f"Row group {rg + 1}/{pf.num_row_groups}: {len(batch)} rows (total {total_rows})")
            del batch, table
            memory.reclaim()
    finally:
        if writer is not None:
            writer.close()
    os.replace(partial_path, output_path)
    return total_rows


def compute_features_chunked(tickers, batch_fn, dividends, benchmark, output_path, chunk_size=150,
                              valuation_fn=recompute_valuation_daily):
    """Run the three passes and write output_path.

    `batch_fn(batch_tickers)` returns the merged price+fundamentals panel for those tickers
    (merge.MergeBatcher). If it has a release(), that is called after Pass 1 to drop the raw
    tables: `del` here would free nothing, since the caller still holds a reference.
    `benchmark`: BOVA11/SPY price features, the market series for Pass 2.
    `valuation_fn`: BR rescales a filing-date ratio to today's close; US has no such ratio
    to rescale and computes it from the close (build_us_dataset.compute_valuation_daily_us).
    """
    tmp_path = output_path.with_suffix(".tmp.parquet")
    slim_path = output_path.with_suffix(".slim.parquet")
    batches = [tickers[i:i + chunk_size] for i in range(0, len(tickers), chunk_size)]

    banner(f"PASS 1/3: PER-TICKER FEATURES IN {len(batches)} BATCHES (chunk_size={chunk_size})")
    _write_ticker_features(batches, batch_fn, dividends, valuation_fn, tmp_path, slim_path)
    getattr(batch_fn, "release", lambda: None)()
    memory.reclaim()

    banner("PASS 2/3: CROSS-SECTIONAL (MARKET/SECTOR) FEATURES")
    cross_sectional = _cross_sectional_features(slim_path, benchmark)
    memory.reclaim()

    banner("PASS 3/3: MERGING CROSS-SECTIONAL FEATURES + CLEANING")
    total_rows = _write_final(tmp_path, cross_sectional, output_path)

    tmp_path.unlink()
    slim_path.unlink()
    print(f"Feature computation complete: {total_rows} rows")
