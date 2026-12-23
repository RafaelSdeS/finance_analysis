"""
yf/prices.py — yfinance OHLCV collector.
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep

import numpy as np
import pandas as pd
import yfinance as yf

from .. import checkpoint, config, validate
from ..storage import _merge_save
from ._common import (
    _bolsai_junction_date,
    _extract_dividends,
    _last_completed_trading_day,
    _prices_fetch_start,
    _reconcile_yfinance_junction,
    _repair_bad_ohlc,
    _retry,
    _yf_symbol,
)

log = logging.getLogger(__name__)

# yfinance's own history is corrupted for some penny stocks with many reverse splits: closes in
# the billions per share. That can't be repaired, so such a ticker is skipped entirely. The
# most expensive real stock (Berkshire Hathaway A) is well under $1M.
_MAX_PLAUSIBLE_PRICE = 10_000_000.0


def _fetch_and_shape_prices(ticker: str, fetch_start: str, suffix: str | None = None,
                             changes_out: dict | None = None) -> pd.DataFrame | None:
    """One ticker's yfinance OHLCV from fetch_start to now, in the on-disk raw-prices schema,
    with split boundaries and inconsistent OHLC repaired. None if yfinance has no usable rows.

    `suffix` overrides config.YF_SUFFIX ("" for US tickers).

    `changes_out`: a dict to fill with this response's corporate actions. "dividends" gets the
    dividend rows, if any; "split" is set to True when there is a split.
    """
    t = yf.Ticker(_yf_symbol(ticker, suffix))
    raw = _retry(lambda: t.history(start=fetch_start, auto_adjust=False, actions=True), f"prices/{ticker}",
                 retry_on_empty=True)
    if raw.empty:
        return None

    if (raw["Close"] > _MAX_PLAUSIBLE_PRICE).any():
        log.warning("prices %s: %d row(s) with an implausible Close (max $%.3g/share) -- "
                    "yfinance's own source data is corrupted for this ticker, not repairable, "
                    "skipping entirely", ticker, (raw["Close"] > _MAX_PLAUSIBLE_PRICE).sum(), raw["Close"].max())
        return None

    raw = _repair_bad_ohlc(raw, ticker)

    # "Adj Close" in this response is exactly what auto_adjust=True would return as Close, so
    # no second request is needed. Non-positive values are vendor corruption.
    if "Adj Close" not in raw.columns:
        log.warning("prices %s: no 'Adj Close' column in yfinance response, skipping", ticker)
        return None
    adj_close = raw["Adj Close"].mask(raw["Adj Close"] <= 0)

    if changes_out is not None:
        divs = _extract_dividends(ticker, raw)
        if len(divs):
            changes_out.setdefault("dividends", []).append(divs)

    # yfinance prices AND volume are already split-adjusted; undo both before each split date to
    # match BolsAI's unadjusted convention. Undoing only the price would leave traded_amount off
    # by the split factor.
    volume = raw["Volume"].astype(float)
    splits = raw["Stock Splits"]
    affected = splits[splits > 0]
    if len(affected):
        if changes_out is not None:
            changes_out["split"] = True
        log.warning("prices %s: split(s) in fetch window %s — reverse-adjusting "
                   "pre-split rows to BolsAI's unadjusted convention",
                   ticker, affected.to_dict())
        for split_date, ratio in affected.items():
            mask = raw.index < split_date
            raw.loc[mask, ["Open", "High", "Low", "Close"]] *= ratio
            volume[mask] /= ratio

    close = raw["Close"]
    ratio = adj_close / close

    out = pd.DataFrame({
        "ticker": ticker,
        "trade_date": raw.index.tz_localize(None),
        "open": raw["Open"].values,
        "high": raw["High"].values,
        "low": raw["Low"].values,
        "close": close.values,
        "adj_open": (raw["Open"] * ratio).values,
        "adj_high": (raw["High"] * ratio).values,
        "adj_low": (raw["Low"] * ratio).values,
        "adj_close": adj_close.values,
        "volume": volume.round().astype(raw["Volume"].dtype).values,
        "volume_adjusted": raw["Volume"].values,
        "traded_amount": (close * volume).values,  # approximation, no yfinance equivalent
        "num_trades": np.nan,  # no equivalent; NaN (not None) keeps the column float64
    })

    return _drop_incomplete_today(out)


def _drop_incomplete_today(df: pd.DataFrame) -> pd.DataFrame:
    """Drop today's still-forming bar. Its low can sit above its open, and one such row fails
    validation for the ticker's whole history. The next run picks up the finalized day."""
    today = pd.Timestamp.now().normalize()
    return df[df["trade_date"] < today].reset_index(drop=True)


# Abort after this many failures in a row: something systemic (stale session, throttling,
# outage) rather than thin coverage, which also clusters but not this deeply.
MAX_CONSECUTIVE_FAILURES = 25

# Looser when resuming: skip_existing leaves only the tickers that failed before, so long runs
# of failures are expected.
MAX_CONSECUTIVE_FAILURES_RESUME = 300

# Negative cache: after this many consecutive empty runs a ticker is presumed dead and skipped
# without a request, except on every Nth run in case it was relisted. Any real response resets it.
EMPTY_RUNS_SKIP_THRESHOLD = 3
EMPTY_RUNS_REPROBE_INTERVAL = 10

# An empty response for a ticker that last traded this long ago says nothing about Yahoo's
# health. Most of the BR universe is such tickers, enough in a row to trip the guard above.
STOPPED_TRADING_DAYS = 120


def _stopped_trading(path) -> bool:
    if not path.exists():
        return False
    last = pd.read_parquet(path, columns=["trade_date"])["trade_date"].max()
    return pd.Timestamp.now() - last > pd.Timedelta(days=STOPPED_TRADING_DAYS)


def collect_prices_yf(tickers: list[str], mode: str, price_dir=None, suffix: str | None = None,
                       floor: str | None = None, skip_existing: bool = False, workers: int = 1,
                       full_refetch: set[str] | None = None,
                       dividend_dir=None, collect_dividends: bool = False) -> set[str] | None:
    """Fetch, validate and save prices for each ticker, with checkpoints.

    `price_dir`/`suffix`/`floor` default to BR. For US pass config.US_PRICES_DIR, "" and an
    early floor; the BolsAI junction logic is then a no-op.

    `skip_existing`: skip tickers whose file exists. Only for resuming a first backfill within
    hours. Normal runs refetch the whole span on purpose, so later dividends reach stored
    history (see _prices_fetch_start).

    `workers`: 1 by default because Yahoo throttles on request volume. Each thread keeps its
    own YF_RATE_LIMIT_SLEEP pace and its own failure streak: across threads, scattered bad
    tickers would look like one long streak.

    `full_refetch`: None refetches everyone in full. A set refetches only those tickers in full
    and the rest tail-only, which is safe for tickers without a new dividend or split. Tail-only
    tickers already current are skipped with no request.

    `collect_dividends`: also save dividends from the same response (to `dividend_dir`) and
    return the set of tickers with a new dividend or split; otherwise returns None. refresh.py
    calls this twice: tail-only to detect changes, then with full_refetch=<that set>. It writes
    only the dividends file, not collect_dividends_yf's checkpoint, so a later standalone run
    walks a never-payer's history once more.
    """
    price_dir = price_dir or config.PRICES_DIR
    dividend_dir = dividend_dir or config.DIVIDENDS_DIR
    cp = checkpoint.load("yf_prices", mode)
    cp_lock = Lock()
    tl = threading.local()
    last_trading_day = _last_completed_trading_day()
    changed: set[str] = set()

    def _one(ticker: str) -> None:
        if skip_existing and (price_dir / f"{ticker}.parquet").exists():
            return
        tail_only = full_refetch is not None and ticker not in full_refetch
        if tail_only:
            last_date = cp.get(ticker, {}).get("last_date")
            if last_date and pd.Timestamp(last_date) >= last_trading_day:
                log.info("prices %s: checkpoint already covers the last completed "
                          "trading day, skipping", ticker)
                return
        empty_runs = cp.get(ticker, {}).get("empty_runs", 0)
        if empty_runs >= EMPTY_RUNS_SKIP_THRESHOLD and empty_runs % EMPTY_RUNS_REPROBE_INTERVAL != 0:
            log.info("prices %s: skipping (negative cache, %d consecutive empty runs, "
                      "next probe at run %d)", ticker, empty_runs,
                      (empty_runs // EMPTY_RUNS_REPROBE_INTERVAL + 1) * EMPTY_RUNS_REPROBE_INTERVAL)
            with cp_lock:
                cp[ticker] = {**cp.get(ticker, {}), "empty_runs": empty_runs + 1}
                checkpoint.save("yf_prices", mode, cp)
            return
        ok = False
        try:
            path = price_dir / f"{ticker}.parquet"
            fetch_start = _prices_fetch_start(cp, ticker, path, floor, tail_only=tail_only)
            # start at the junction date itself, the anchor for the reconciliation
            junction_date = _bolsai_junction_date(path, fetch_start)
            actual_fetch_start = str(junction_date.date()) if junction_date is not None else fetch_start

            changes: dict = {} if collect_dividends else None
            df = _fetch_and_shape_prices(ticker, actual_fetch_start, suffix, changes_out=changes)
            if df is None:
                log.info("prices %s: no new rows (delisted/renamed/no yfinance coverage?)", ticker)
                with cp_lock:
                    cp[ticker] = {**cp.get(ticker, {}), "empty_runs": empty_runs + 1}
                    checkpoint.save("yf_prices", mode, cp)
                if _stopped_trading(path):
                    return  # expected: neither a failure nor proof that Yahoo answers
            else:
                if collect_dividends:
                    div_parts = changes.get("dividends", [])
                    if div_parts:
                        div_df = pd.concat(div_parts, ignore_index=True)
                        div_path = dividend_dir / f"{ticker}.parquet"
                        saved_divs = _merge_save(div_df, div_path, "ex_date",
                                                  validate.validate_dividends, f"dividends/{ticker}")
                        if saved_divs is not None:
                            changed.add(ticker)
                    if changes.get("split"):
                        changed.add(ticker)

                df = _reconcile_yfinance_junction(ticker, path, df, junction_date)
                if df.empty:
                    log.info("prices %s: no new rows past the reconciled junction", ticker)
                    ok = True  # a real fetch succeeded, just nothing new -- not a failure signal
                    if empty_runs:
                        with cp_lock:
                            cp[ticker] = {**cp[ticker], "empty_runs": 0}
                            checkpoint.save("yf_prices", mode, cp)
                else:
                    saved = _merge_save(df, path, "trade_date", validate.validate_prices, f"prices/{ticker}")
                    if saved is not None:
                        ok = True
                        with cp_lock:
                            cp[ticker] = {"last_date": str(saved["trade_date"].max().date()), "rows": len(saved)}
                            checkpoint.save("yf_prices", mode, cp)
                        log.info("prices %s: %d total rows", ticker, len(saved))
        except Exception as e:
            log.warning("prices %s: skipping after error: %s", ticker, e)
        finally:
            sleep(config.YF_RATE_LIMIT_SLEEP)

        streak = 0 if ok else getattr(tl, "consecutive_failures", 0) + 1
        tl.consecutive_failures = streak
        threshold = MAX_CONSECUTIVE_FAILURES_RESUME if skip_existing else MAX_CONSECUTIVE_FAILURES
        if streak >= threshold:
            raise RuntimeError(
                f"{streak} consecutive tickers failed (most recently {ticker}) -- "
                "genuine coverage gaps don't run this deep; this looks systemic (stale "
                "connection, real Yahoo throttling, an outage), not coincidence. Aborting "
                "rather than silently mislabeling the rest of the run as 'no coverage'."
            )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_one, tickers))

    return changed if collect_dividends else None
