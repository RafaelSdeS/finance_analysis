"""
yf/_common.py — shared fetch/repair helpers behind every yfinance collector.
"""

import logging
from time import sleep

import numpy as np
import pandas as pd

from .. import config

log = logging.getLogger(__name__)


def _yf_symbol(ticker: str, suffix: str | None = None) -> str:
    return config.TICKER_ALIASES.get(ticker, ticker) + (config.YF_SUFFIX if suffix is None else suffix)


def _retry(fn, label: str, retry_on_empty: bool = False):
    """Call fn() with doubling backoff; yfinance raises no typed exceptions worth telling apart.

    `retry_on_empty` also retries an empty result: under load yfinance returns an empty
    DataFrame, with no exception, for live tickers. Only for price history; for dividends and
    splits empty is a legitimate answer. The empty result is still returned once retries run
    out, so a ticker with no coverage degrades gracefully.
    """
    last_err = None
    for attempt in range(config.YF_RETRIES):
        try:
            result = fn()
            is_last = attempt == config.YF_RETRIES - 1
            if retry_on_empty and not is_last and hasattr(result, "empty") and result.empty:
                wait = config.YF_RETRY_SLEEP * 2 ** attempt
                log.warning("%s: empty result (possible transient issue), retry in %ds", label, wait)
                sleep(wait)
                continue
            return result
        except Exception as e:
            last_err = e
            wait = config.YF_RETRY_SLEEP * 2 ** attempt
            log.warning("%s: yfinance error (%s), retry in %ds", label, e, wait)
            sleep(wait)
    raise RuntimeError(f"max retries exceeded for {label}: {last_err}")


def _seed_last_date(cp: dict, ticker: str, path, col: str) -> str | None:
    """Last date already collected, or None. In order:

    1. the checkpoint, only if its file still exists -- otherwise deleting files would make
       every stale entry read as "up to date" and silently skip collection;
    2. the max date on disk, so a first update doesn't redownload the full history;
    3. `checked_through`: this ticker was searched up to that date and had nothing (most US
       tickers pay no dividends, so no file ever appears). A separate key because it never
       claims that rows are on disk.
    """
    if ticker in cp and path.exists():
        return cp[ticker].get("last_date") or cp[ticker].get("last_quarter")
    if path.exists():
        return str(pd.read_parquet(path, columns=[col])[col].max().date())
    return cp.get(ticker, {}).get("checked_through")


TRUSTED_MIN_YF_ROWS = 10  # below this, a recorded yfinance span looks truncated, not genuine

# A tail-only fetch goes back this far, so a dividend Yahoo publishes up to this late is noticed too.
TAIL_OVERLAP_DAYS = 30


def _prices_fetch_start(cp: dict, ticker: str, path, floor: str | None = None, tail_only: bool = False) -> str:
    """Where to start the prices fetch from.

    auto_adjust=True anchors adj_close to the fetch date. Fetching only new rows would leave
    each batch on its own basis, and later dividends would never reach stored history. So once
    yfinance rows exist on disk (NaN num_trades, a BolsAI-only field), refetch from the
    EARLIEST of them. With none on disk, start the day after the last row.

    `tail_only`: start TAIL_OVERLAP_DAYS before the last stored day instead. The overlap shows whether
    the stored adj_close is still on today's basis (prices.py's _basis_changed).

    Fewer than TRUSTED_MIN_YF_ROWS yfinance rows is treated as a truncated fetch and restarts
    from the floor; anchoring on it would lock the ticker out of its real history. Harmless
    for a genuinely new listing.

    `floor` overrides config.START_DATE when there is no data at all (US goes back to 1962).
    """
    if path.exists():
        yf_start = pd.read_parquet(path, columns=["trade_date", "num_trades"])
        yf_start = yf_start[yf_start["num_trades"].isna()]
        if len(yf_start) >= TRUSTED_MIN_YF_ROWS:
            first, last = yf_start["trade_date"].agg(["min", "max"])
            return str(max(first, last - pd.Timedelta(days=TAIL_OVERLAP_DAYS) if tail_only else first).date())
        if len(yf_start):
            log.warning("prices %s: only %d yfinance row(s) on disk (below the %d-row trust "
                        "floor) -- treating as a possibly-truncated fetch, retrying from the "
                        "deep floor instead of anchoring on it", ticker, len(yf_start), TRUSTED_MIN_YF_ROWS)
            return floor or config.START_DATE
    last = _seed_last_date(cp, ticker, path, "trade_date")
    return (pd.to_datetime(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") \
        if last else (floor or config.START_DATE)


def _bolsai_junction_date(path, fetch_start: str) -> pd.Timestamp | None:
    """Date of the last BolsAI row right before a yfinance-era refetch starting at
    `fetch_start`. None when there is no BolsAI history before it to reconcile against."""
    if not path.exists():
        return None
    existing = pd.read_parquet(path, columns=["trade_date", "num_trades"])
    bolsai_rows = existing[existing["num_trades"].notna()]
    if bolsai_rows.empty:
        return None
    junction = bolsai_rows["trade_date"].max()
    if junction >= pd.Timestamp(fetch_start):
        return None
    return junction


def _reconcile_yfinance_junction(ticker: str, path, df: pd.DataFrame,
                                  junction_date: pd.Timestamp | None) -> pd.DataFrame:
    """Rescale a fresh yfinance batch to the frozen BolsAI basis at the junction date.

    Each fetch re-anchors the yfinance era to "now" while the BolsAI rows before it stay
    frozen, so every later dividend would widen a gap at the junction. The factor comes from
    the junction date's own two values; only the yfinance side is rescaled.

    `df` must include the junction date (the caller fetches from it). That row is always
    dropped from the result: on disk it belongs to BolsAI.
    """
    if junction_date is None or df.empty:
        return df
    if junction_date not in set(df["trade_date"]):
        return df  # fetch didn't return the junction row (holiday/gap) -- nothing to anchor on

    existing = pd.read_parquet(path, columns=["trade_date", "num_trades", "adj_close"])
    bolsai_junction = existing[(existing["trade_date"] == junction_date) & existing["num_trades"].notna()]
    yf_junction = df.loc[df["trade_date"] == junction_date, "adj_close"]

    if not bolsai_junction.empty and len(yf_junction):
        bolsai_adj = bolsai_junction["adj_close"].iloc[0]
        yf_adj = yf_junction.iloc[0]
        if pd.notna(bolsai_adj) and pd.notna(yf_adj) and yf_adj != 0:
            factor = bolsai_adj / yf_adj
            if abs(factor - 1.0) > 1e-9:
                for col in ("adj_open", "adj_high", "adj_low", "adj_close"):
                    df[col] = df[col] * factor
                log.info("prices %s: reconciled yfinance-era adj_* to frozen BolsAI "
                          "junction basis at %s (factor=%.6f)",
                          ticker, junction_date.date(), factor)

    return df[df["trade_date"] != junction_date].reset_index(drop=True)


def _repair_bad_ohlc(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Collapse rows with inconsistent Open/High/Low/Close to their Close.

    yfinance has two such glitches: a non-positive Open/High/Low on a valid trading day, and
    an Open or Close outside that day's [Low, High]. Left alone, one bad historical day fails
    validate_prices for the whole ticker on every run, since the full span is refetched.
    """
    o, h, lo, c = raw["Open"], raw["High"], raw["Low"], raw["Close"]
    non_positive = (raw[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
    bracket_violation = (o < lo) | (o > h) | (c < lo) | (c > h) | (h < lo)
    bad = (non_positive | bracket_violation) & (c > 0)
    if bad.any():
        log.warning("prices %s: %d rows with internally-inconsistent OHLC from yfinance — "
                    "collapsing to Close (known vendor glitch)", ticker, bad.sum())
        close_fill = raw.loc[bad, "Close"]
        for col in ("Open", "High", "Low", "Close"):
            raw.loc[bad, col] = close_fill
    return raw


def _extract_dividends(ticker: str, raw: pd.DataFrame) -> pd.DataFrame:
    """The Dividends column of an already-fetched prices response, in the on-disk dividends
    schema (same shape as collect_dividends_yf). Possibly empty, never None.

    Yahoo divides each dividend by every later split. Undo that, as prices.py does for price and
    volume: `value_per_share` is what was paid per share held that day. The response always runs
    to today, so it lists every split it applied."""
    none = pd.Series(0.0, index=raw.index)
    divs, splits = raw.get("Dividends", none), raw.get("Stock Splits", none)
    divs, splits = divs[divs > 0], splits[splits > 0]
    later_splits = np.array([splits[splits.index > d].prod() for d in divs.index], dtype=float)
    return pd.DataFrame({
        "ex_date": divs.index.tz_localize(None),
        "payment_date": None,
        "type": "UNKNOWN",  # ponytail: yfinance can't distinguish JCP vs Dividendo
        "value_per_share": divs.values * later_splits,
        "adjusted": False,
        "ticker": ticker,
    })


def _last_completed_trading_day() -> pd.Timestamp:
    """Most recent weekday before today: the freshest a checkpoint can be, since today's row is
    always dropped. Ignores holidays, which cost one cheap empty fetch."""
    d = pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    while d.weekday() >= 5:  # Sat=5, Sun=6
        d -= pd.Timedelta(days=1)
    return d
