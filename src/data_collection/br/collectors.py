"""
collectors.py — BolsAI collectors (paid API): prices, fundamentals, company info, dividends.
Each one fetches, validates, saves idempotently and checkpoints.
"""

import logging
from datetime import datetime
from time import sleep

import pandas as pd

from .. import checkpoint, client, config, validate
from ..storage import _chunk_dates, _merge_save, is_complete
from ..ratios import FUND_FULL_COLS

log = logging.getLogger(__name__)

# BolsAI price API field -> stored parquet column
PRICE_RENAME = {
    "adjusted_open": "adj_open",
    "adjusted_high": "adj_high",
    "adjusted_low": "adj_low",
    "adjusted_close": "adj_close",
    "adjusted_volume": "volume_adjusted",
}


# ---------------------------------------------------------------------------
# BolsAI: all tickers (full-scale ticker universe)
# ---------------------------------------------------------------------------

def get_all_tickers_raw() -> list[str]:
    """Full /stocks/ universe, unfiltered (~5,400 tickers incl. BDRs, funds,
    and delisted names — the endpoint enumerates everything ever traded)."""
    c = client.make_client(config.BOLSAI_BASE, config.BOLSAI_API_KEY)
    try:
        tickers, offset = [], 0
        while True:
            d = client.get_json(c, "/stocks/", {"limit": 500, "offset": offset})
            batch = d.get("tickers", [])
            if not batch:
                break
            tickers += batch
            offset += len(batch)
            if len(batch) < 500:
                break
        return tickers
    finally:
        c.close()


# ---------------------------------------------------------------------------
# BolsAI prices
# ---------------------------------------------------------------------------

def _fetch_price_window(c, ticker, start, end):
    d = client.get_json(c, f"/stocks/{ticker}/history",
                        {"limit": config.PRICE_LIMIT, "start": start, "end": end})
    return d.get("prices", [])


def collect_prices(tickers: list[str], mode: str):
    c = client.make_client(config.BOLSAI_BASE, config.BOLSAI_API_KEY)
    cp = checkpoint.load("prices", mode)
    # Tickers the API has no data for are skipped without using up retries, but probed again
    # periodically so an outage can't blacklist a live one.
    skip = checkpoint.load_skip(cp)

    def _mark_skip(ticker):
        checkpoint.mark_skip("prices", mode, cp, skip, ticker)

    try:
        for ticker in tickers:
            if checkpoint.should_skip(skip, ticker):
                log.info("prices %s: in skip list (no data on previous run)", ticker)
                _mark_skip(ticker)  # advance the counter toward the next re-probe
                continue
            try:
                # Always from the floor: this is a one-time backfill, and a checkpoint can
                # outlive its file, in which case its last_date would truncate the history.
                path = config.PRICES_DIR / f"{ticker}.parquet"
                if is_complete(path, validate.PRICE_COLS):
                    log.info("prices %s: already collected, skipping", ticker)
                    continue
                end = datetime.now().strftime("%Y-%m-%d")
                windows = list(_chunk_dates(config.START_DATE, end, config.PRICE_CHUNK_YEARS))

                records = []
                for s, e in windows:
                    records += _fetch_price_window(c, ticker, s, e)
                if not records:
                    log.info("prices %s: no new rows", ticker)
                    _mark_skip(ticker)  # full-history fetch came back empty = API has nothing
                    continue

                df = pd.DataFrame(records).rename(columns=PRICE_RENAME)
                df["ticker"] = ticker
                df = df[validate.PRICE_COLS]

                saved = _merge_save(df, path, "trade_date", validate.validate_prices, f"prices/{ticker}")
                if saved is not None:
                    cp[ticker] = {"last_date": str(saved["trade_date"].max().date()), "rows": len(saved)}
                    checkpoint.save("prices", mode, cp)
                    checkpoint.clear_skip("prices", mode, cp, skip, ticker)
                    log.info("prices %s: %d total rows", ticker, len(saved))
            except Exception as e:
                log.warning("prices %s: skipping after error: %s", ticker, e)
                _mark_skip(ticker)
            finally:
                sleep(config.RATE_LIMIT_SLEEP)
    finally:
        c.close()


# ---------------------------------------------------------------------------
# BolsAI fundamentals
# ---------------------------------------------------------------------------

def collect_fundamentals(tickers: list[str], mode: str):
    c = client.make_client(config.BOLSAI_BASE, config.BOLSAI_API_KEY)
    cp = checkpoint.load("fundamentals", mode)
    skip = checkpoint.load_skip(cp)

    def _mark_skip(ticker):
        checkpoint.mark_skip("fundamentals", mode, cp, skip, ticker)

    try:
        for ticker in tickers:
            if checkpoint.should_skip(skip, ticker):
                log.info("fundamentals %s: in skip list (no data on previous run)", ticker)
                _mark_skip(ticker)  # advance the counter toward the next re-probe
                continue
            try:
                path = config.FUND_DIR / f"{ticker}.parquet"
                # the full schema, not validate.FUND_COLS, which is only a required subset
                if is_complete(path, FUND_FULL_COLS):
                    log.info("fundamentals %s: already collected, skipping", ticker)
                    continue
                d = client.get_json(c, f"/fundamentals/{ticker}/history", {"limit": config.FUND_LIMIT})
                hist = d.get("history", [])
                if not hist:
                    log.warning("fundamentals %s: no data", ticker)
                    _mark_skip(ticker)
                    continue

                df = pd.DataFrame(hist)
                df["ticker"] = ticker

                # BolsAI reports in BRL thousands; everything on disk is in full units.
                for level_col in ("net_income", "equity", "net_revenue", "total_debt",
                                   "ebitda", "ebit", "net_debt", "cash", "total_assets",
                                   "current_assets", "current_liabilities"):
                    if level_col in df.columns:
                        df[level_col] = df[level_col] * 1000.0

                saved = _merge_save(df, path, "reference_date",
                                    validate.validate_fundamentals, f"fundamentals/{ticker}")
                if saved is not None:
                    cp[ticker] = {"last_quarter": str(saved["reference_date"].max().date()), "rows": len(saved)}
                    checkpoint.save("fundamentals", mode, cp)
                    checkpoint.clear_skip("fundamentals", mode, cp, skip, ticker)
                    log.info("fundamentals %s: %d quarters", ticker, len(saved))
            except Exception as e:
                log.warning("fundamentals %s: skipping after error: %s", ticker, e)
                _mark_skip(ticker)
            finally:
                sleep(config.RATE_LIMIT_SLEEP)
    finally:
        c.close()


# ---------------------------------------------------------------------------
# BolsAI company info
# ---------------------------------------------------------------------------

COMPANY_FIELDS = ["ticker", "ticker_primary", "corporate_name", "trade_name",
                  "cvm_code", "cnpj", "sector", "status"]


def _fetch_all_companies(c, status: str | None = None):
    """All companies, as {ticker_primary: info}. status=None lists the active ones,
    "CANCELADA" the delisted ones."""
    all_companies = {}
    offset = 0
    params = {"offset": offset, "limit": 500}
    if status:
        params["status"] = status

    while True:
        d = client.get_json(c, "/companies/", params)
        batch = d.get("data", [])
        if not batch:
            break
        for co in batch:
            ticker = str(co.get("ticker_primary", "")).strip().upper()
            # skip companies with no real ticker (BolsAI falls back to the
            # numeric CVM code in ticker_primary for never-listed holding cos)
            if ticker and not ticker.isdigit():
                all_companies[ticker] = co
        offset += len(batch)
        params["offset"] = offset
        if len(batch) < 500:  # last page
            break
    return all_companies


def collect_company_info(tickers: list[str], mode: str):
    c = client.make_client(config.BOLSAI_BASE, config.BOLSAI_API_KEY)
    cp = checkpoint.load("company_info", mode)
    done = set(cp.get("done", []))
    path = config.COMPANY_INFO_PATH
    # Also skip tickers already in the parquet file (checkpoint-resilient)
    if path.exists():
        existing = set(pd.read_parquet(path)["ticker"].dropna().unique())
        done.update(existing)
    try:
        # Active companies plus delisted ones
        all_companies = _fetch_all_companies(c, status=None)  # ATIVO
        all_companies.update(_fetch_all_companies(c, status="CANCELADA"))  # + CANCELADA (dict.update dedupes by key)

        rows = []
        # First the requested tickers
        for ticker in tickers:
            if ticker in done:
                log.info("company %s: already collected", ticker)
                continue
            co = all_companies.get(ticker)
            if co:
                row = {**{f: co.get(f) for f in COMPANY_FIELDS}, "ticker": ticker}
                rows.append(row)
                log.info("company %s: matched", ticker)
            else:
                log.warning("company %s: not found on B3", ticker)
            done.add(ticker)
            checkpoint.save("company_info", mode, {"done": sorted(done)})

        # Then every other company not saved yet, which costs no extra API calls
        for ticker_primary, co in all_companies.items():
            if ticker_primary in done:
                continue
            row = {**{f: co.get(f) for f in COMPANY_FIELDS}, "ticker": ticker_primary}
            rows.append(row)
            log.info("company %s: recovered (non-ATIVO: %s)", ticker_primary, co.get("status"))
            done.add(ticker_primary)

        if not rows:
            log.info("company_info: no new companies collected")
            return
        df_new = pd.DataFrame(rows, columns=COMPANY_FIELDS)
        if path.exists():
            df_new = pd.concat([pd.read_parquet(path), df_new], ignore_index=True)
        df_new = df_new.drop_duplicates("ticker", keep="last").sort_values("ticker").reset_index(drop=True)
        vr = validate.validate_company_info(df_new)
        if not vr.passed:
            log.error("company_info validation FAILED: %s", vr.errors)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        df_new.to_parquet(path, index=False)
        log.info("company_info: %d total companies", len(df_new))
    finally:
        c.close()


# ---------------------------------------------------------------------------
# BolsAI dividends
# ---------------------------------------------------------------------------

def collect_dividends(tickers: list[str], mode: str):
    c = client.make_client(config.BOLSAI_BASE, config.BOLSAI_API_KEY)
    try:
        for ticker in tickers:
            try:
                path = config.DIVIDENDS_DIR / f"{ticker}.parquet"
                if is_complete(path, validate.DIVIDEND_COLS):
                    log.info("dividends %s: already collected, skipping", ticker)
                    continue
                d = client.get_json(c, f"/dividends/{ticker}", {"years": config.DIVIDENDS_YEARS})
                payments = d.get("payments", [])
                if not payments:
                    log.warning("dividends %s: no data", ticker)
                    continue
                df = pd.DataFrame(payments)
                df["ticker"] = ticker
                # Announced dividends can have a future ex_date, which the validator rejects for
                # the whole batch: drop just those rows.
                df["ex_date"] = pd.to_datetime(df["ex_date"])
                future = df["ex_date"] > pd.Timestamp.now() + pd.Timedelta(days=2)
                if future.any():
                    log.info("dividends %s: dropping %d rows with future ex_date", ticker, future.sum())
                    df = df[~future]
                if df.empty:
                    log.warning("dividends %s: no data after dropping future rows", ticker)
                    continue
                saved = _merge_save(df, path, "ex_date", validate.validate_dividends, f"dividends/{ticker}")
                if saved is not None:
                    log.info("dividends %s: %d payments", ticker, len(saved))
            except Exception as e:
                log.warning("dividends %s: skipping after error: %s", ticker, e)
            finally:
                sleep(config.RATE_LIMIT_SLEEP)
    finally:
        c.close()
