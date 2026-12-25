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


def _fetch_and_shape_prices(ticker: str, fetch_start: str,
                             suffix: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(prices, dividends) of one ticker from fetch_start to now, both from the same response and in
    their on-disk schemas, with split boundaries and inconsistent OHLC repaired. None if yfinance
    has no usable rows. `suffix` overrides config.YF_SUFFIX ("" for US tickers)."""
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

    dividends = _extract_dividends(ticker, raw)

    # yfinance prices AND volume are already split-adjusted; undo both before each split date to
    # match BolsAI's unadjusted convention. Undoing only the price would leave traded_amount off
    # by the split factor.
    volume = raw["Volume"].astype(float)
    splits = raw["Stock Splits"]
    affected = splits[splits > 0]
    if len(affected):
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

    return _drop_incomplete_today(out), dividends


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


def _basis_changed(path, tail: pd.DataFrame) -> bool:
    """Whether a dividend or split left the stored adj_close stale. Yahoo rewrites every earlier
    adj_close at each one, so the days both stored and in `tail` disagree. No common day counts as
    changed. An event older than the overlap goes unnoticed: only a full refresh repairs that."""
    stored = pd.read_parquet(path, columns=["trade_date", "adj_close"])
    both = stored.merge(tail[["trade_date", "adj_close"]], on="trade_date", suffixes=("", "_new")).dropna()
    return both.empty or not np.allclose(both["adj_close"], both["adj_close_new"], rtol=1e-5, atol=0)


def _refresh_ticker(ticker: str, path, cp: dict, floor: str | None, suffix: str | None,
                     tail_only: bool, dividend_dir) -> pd.DataFrame | None:
    """Fetch and save one ticker. Returns its stored history, or None when Yahoo has nothing for it.
    Raises when the fetched rows fail validation."""
    def start(tail: bool) -> tuple[str, pd.Timestamp | None]:
        first = _prices_fetch_start(cp, ticker, path, floor, tail_only=tail)
        # start at the junction date itself, the anchor for the reconciliation
        junction = _bolsai_junction_date(path, first)
        return (first if junction is None else str(junction.date())), junction

    fetch_start, junction = start(tail_only)
    fetched = _fetch_and_shape_prices(ticker, fetch_start, suffix)
    full_start = start(False)[0]
    if fetched is not None and fetch_start != full_start and _basis_changed(path, fetched[0]):
        log.info("prices %s: dividend or split since the last run, refetching in full", ticker)
        fetched = _fetch_and_shape_prices(ticker, full_start, suffix)
    if fetched is None:
        return None

    prices, dividends = fetched
    if dividend_dir is not None and len(dividends):
        _merge_save(dividends, dividend_dir / f"{ticker}.parquet", "ex_date",
                    validate.validate_dividends, f"dividends/{ticker}")
    prices = _reconcile_yfinance_junction(ticker, path, prices, junction)
    if prices.empty:
        log.info("prices %s: no new rows past the reconciled junction", ticker)
        return pd.read_parquet(path, columns=["trade_date"])
    saved = _merge_save(prices, path, "trade_date", validate.validate_prices, f"prices/{ticker}")
    if saved is None:
        raise ValueError("fetched rows failed validation")
    log.info("prices %s: %d total rows", ticker, len(saved))
    return saved


def collect_prices_yf(tickers: list[str], mode: str, price_dir=None, suffix: str | None = None,
                       floor: str | None = None, skip_existing: bool = False, workers: int = 1,
                       tail_only: bool = False, dividend_dir=None) -> None:
    """Fetch, validate and save prices for each ticker, with checkpoints.

    `price_dir`/`suffix`/`floor` default to BR. For US pass config.US_PRICES_DIR, "" and an
    early floor; the BolsAI junction logic is then a no-op.

    `skip_existing`: skip tickers whose file exists. Only for resuming a first backfill within
    hours. Normal runs refetch the whole span on purpose, so later dividends reach stored
    history (see _prices_fetch_start).

    `workers`: 1 by default because Yahoo throttles on request volume. Each thread keeps its
    own YF_RATE_LIMIT_SLEEP pace and its own failure streak: across threads, scattered bad
    tickers would look like one long streak.

    `tail_only`: fetch only what is new, and the whole span just for tickers with a dividend or
    split since the last run. Tickers already current are skipped with no request.

    `dividend_dir`: also save the dividends of the same response there. None = don't. It writes
    only the dividends file, not collect_dividends_yf's checkpoint, so a later standalone run
    walks a never-payer's history once more.
    """
    price_dir = price_dir or config.PRICES_DIR
    cp = checkpoint.load("yf_prices", mode)
    cp_lock = Lock()
    tl = threading.local()
    last_trading_day = _last_completed_trading_day()

    def _set_checkpoint(ticker: str, entry: dict) -> None:
        # The lock covers the update and the save: checkpoint.save() copies the dict, which fails if
        # another thread inserts a key meanwhile.
        with cp_lock:
            cp[ticker] = entry
            checkpoint.save("yf_prices", mode, cp)

    def _one(ticker: str) -> None:
        path = price_dir / f"{ticker}.parquet"
        if skip_existing and path.exists():
            return
        entry = cp.get(ticker, {})
        last_date = entry.get("last_date")
        if tail_only and last_date and pd.Timestamp(last_date) >= last_trading_day:
            log.info("prices %s: already covers the last completed trading day, skipping", ticker)
            return
        empty_runs = entry.get("empty_runs", 0)
        if empty_runs >= EMPTY_RUNS_SKIP_THRESHOLD and empty_runs % EMPTY_RUNS_REPROBE_INTERVAL != 0:
            log.info("prices %s: skipping (negative cache, %d consecutive empty runs, "
                      "next probe at run %d)", ticker, empty_runs,
                      (empty_runs // EMPTY_RUNS_REPROBE_INTERVAL + 1) * EMPTY_RUNS_REPROBE_INTERVAL)
            _set_checkpoint(ticker, {**entry, "empty_runs": empty_runs + 1})
            return

        ok = False
        try:
            saved = _refresh_ticker(ticker, path, cp, floor, suffix, tail_only, dividend_dir)
            if saved is None:
                log.info("prices %s: no new rows (delisted/renamed/no yfinance coverage?)", ticker)
                _set_checkpoint(ticker, {**entry, "empty_runs": empty_runs + 1})
                if _stopped_trading(path):
                    return  # expected: neither a failure nor proof that Yahoo answers
            else:
                ok = True
                _set_checkpoint(ticker, {"last_date": str(saved["trade_date"].max().date()), "rows": len(saved)})
        except Exception as e:
            log.error("prices %s: skipping after error: %s", ticker, e)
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
