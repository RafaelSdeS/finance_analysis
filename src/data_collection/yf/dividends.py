"""
yf/dividends.py — yfinance collectors for dividends/JCP and corporate events (splits).
"""

import logging
import numpy as np
import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep

from .. import checkpoint, config, validate
from ..storage import _merge_save
from ._common import _extract_dividends, _last_completed_trading_day, _retry, _seed_last_date, _yf_symbol

log = logging.getLogger(__name__)


def collect_dividends_yf(tickers: list[str], mode: str, dividend_dir=None,
                          suffix: str | None = None, floor: str | None = None,
                          workers: int = 4) -> set[str]:
    """Collect new dividends per ticker. Returns the tickers with a new dividend or split in the
    fetched window: the only ones whose stored adj_close can be stale, so they are what
    collect_prices_yf's `full_refetch` needs.

    `dividend_dir`/`suffix`/`floor` default to BR; US passes config.US_DIVIDENDS_DIR, "" and an
    early floor.

    `workers`: each thread keeps its own YF_RATE_LIMIT_SLEEP pace. Kept low because Yahoo
    throttles on total volume.
    """
    dividend_dir = dividend_dir or config.DIVIDENDS_DIR
    cp = checkpoint.load("yf_dividends", mode)
    cp_lock = Lock()
    changed: set[str] = set()
    checked_through = str(_last_completed_trading_day().date())

    def _mark_checked(ticker: str) -> None:
        # A ticker that never paid gets no file; without this its whole history would be walked
        # again on every run. The lock covers the update and the save: checkpoint.save() copies
        # the dict, which fails if another thread inserts a key meanwhile.
        with cp_lock:
            cp[ticker] = {**cp.get(ticker, {}), "checked_through": checked_through}
            checkpoint.save("yf_dividends", mode, cp)

    def _one(ticker: str) -> None:
        try:
            path = dividend_dir / f"{ticker}.parquet"
            start = _seed_last_date(cp, ticker, path, "ex_date")
            fetch_start = (pd.to_datetime(start) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") \
                if start else (floor or config.START_DATE)

            t = yf.Ticker(_yf_symbol(ticker, suffix))
            hist = _retry(lambda: t.history(start=fetch_start, actions=True), f"dividends/{ticker}")
            if hist.empty:
                log.info("dividends %s: no new rows", ticker)
                _mark_checked(ticker)
                return

            # A split alone also makes the stored adj_close stale, even with no dividend rows.
            if "Stock Splits" in hist.columns and (hist["Stock Splits"] > 0).any():
                changed.add(ticker)

            df = _extract_dividends(ticker, hist)
            if df.empty:
                log.info("dividends %s: no new dividend rows", ticker)
                _mark_checked(ticker)
                return
            changed.add(ticker)

            saved = _merge_save(df, path, "ex_date", validate.validate_dividends, f"dividends/{ticker}")
            if saved is not None:
                with cp_lock:
                    cp[ticker] = {"last_date": str(saved["ex_date"].max().date()), "rows": len(saved)}
                    checkpoint.save("yf_dividends", mode, cp)
                log.info("dividends %s: %d total payments", ticker, len(saved))
        except Exception as e:
            log.warning("dividends %s: skipping after error: %s", ticker, e)
        finally:
            sleep(config.YF_RATE_LIMIT_SLEEP)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_one, tickers))
    return changed


def collect_splits_yf(tickers: list[str], mode: str, workers: int = 4) -> None:
    """Splits from yfinance in the corporate-events schema that repair.py reads. Refetches the
    full history each run (one light request per ticker); `_merge_save` removes duplicates.
    `mode` is unused, kept so every collector has the same signature.

    `factor` is new shares per old share (2.0 for a 2:1 split). repair.py tries both directions,
    so older rows with the inverse convention still match.
    """
    def _one(ticker: str) -> pd.DataFrame | None:
        try:
            splits = _retry(lambda: yf.Ticker(_yf_symbol(ticker)).splits, f"splits/{ticker}")
        except Exception as e:
            log.warning("splits %s: skipping after error: %s", ticker, e)
            return None
        finally:
            sleep(config.YF_RATE_LIMIT_SLEEP)
        if splits is None or splits.empty:
            return None
        ratio = splits.to_numpy(dtype=float)
        return pd.DataFrame({
            "ticker": ticker,
            "date": splits.index.tz_localize(None),
            "type": np.where(ratio >= 1, "SPLIT", "INPLIT"),
            "ratio_from": 1.0,
            "ratio_to": ratio,
            "description": [f"1:{r:g}" for r in ratio],
            "factor": ratio,
        })

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = [df for df in ex.map(_one, tickers) if df is not None]
    if not rows:
        log.info("splits: no new corporate events")
        return
    df = pd.concat(rows, ignore_index=True)
    saved = _merge_save(df, config.CORP_EVENTS_PATH, "date",
                         validate.validate_corporate_events, "corporate_events")
    if saved is not None:
        log.info("splits: %d total rows", len(saved))
