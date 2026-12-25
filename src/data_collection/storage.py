"""
storage.py — append, dedup, validate and write parquet files; shared by every collector.
"""

import logging
from datetime import datetime, timedelta

import pandas as pd
import pyarrow.parquet as pq

log = logging.getLogger(__name__)


def is_complete(path, required_cols) -> bool:
    """True if `path` exists and has every column in `required_cols`. Collectors skip on this
    rather than on path.exists(), so files from before a column was added get rebuilt. Extra
    columns are fine. An unreadable file counts as incomplete.
    """
    if not path.exists():
        return False
    try:
        present = set(pq.read_schema(path).names)
    except Exception as e:
        log.warning("%s: unreadable parquet schema (%s) -- treating as incomplete", path.name, e)
        return False
    missing = set(required_cols) - present
    if missing:
        log.info("%s: re-collecting, missing column(s) %s", path.name, sorted(missing))
        return False
    return True


def _chunk_dates(start: str, end: str, years: int):
    """Yield (start, end) ISO windows of <= `years` each, to stay under API caps. DateOffset
    handles Feb 29, where a plain datetime() with the year added would raise."""
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    while s <= e:
        chunk_end = min(pd.Timestamp(s) + pd.DateOffset(years=years), pd.Timestamp(e))
        yield s.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        s = chunk_end.to_pydatetime() + timedelta(days=1)


def write_parquet(df: pd.DataFrame, path) -> None:
    """Every collector writes through here. An interrupted run leaves the old file intact, never a
    truncated one: some of this history was paid for and can't be downloaded again."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _merge_save(df_new, path, date_col, validator, ticker_label=""):
    """Append to the parquet, dedup on date_col, validate, write. Idempotent. Only the new batch
    is validated, so an old glitch already on disk doesn't block new rows forever."""
    df_new = df_new.copy()
    df_new[date_col] = pd.to_datetime(df_new[date_col])
    dedup_cols = ["ticker", date_col] if "ticker" in df_new.columns else [date_col]
    df_new = df_new.drop_duplicates(subset=dedup_cols, keep="last")

    vr = validator(df_new)
    if not vr.passed:
        log.error("%s validation FAILED: %s", ticker_label, vr.errors)
        return None
    for w in vr.warnings:
        log.warning("%s: %s", ticker_label, w)

    if path.exists():
        df_old = pd.read_parquet(path)
        df_old[date_col] = pd.to_datetime(df_old[date_col])
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df = (df.drop_duplicates(subset=dedup_cols, keep="last")
            .sort_values(date_col)
            .reset_index(drop=True))
    write_parquet(df, path)
    return df
