"""cvm/company_info.py — refreshes status and sector in company_info.parquet, and adds missing
companies, from CVM's registry (cvm/delistings.py).
"""

import logging

import numpy as np
import pandas as pd

from .. import config
from .crosswalk import CROSSWALK_PATH, build_crosswalk
from .delistings import build_delist_events
from .sectors import sector_by_ticker

log = logging.getLogger("cvm")

_COLS = ["ticker", "ticker_primary", "corporate_name", "trade_name",
         "cvm_code", "cnpj", "sector", "status"]

# CVM's status is per company, not per ticker: a retired code whose company trades under a new one
# still reads ATIVO. So a ticker only goes back to ATIVO if its own price is recent.
_REACTIVATION_STALE_DAYS = 120


def _recently_traded(ticker: str) -> bool:
    path = config.PRICES_DIR / f"{ticker}.parquet"
    if not path.exists():
        return False
    last = pd.read_parquet(path, columns=["trade_date"])["trade_date"].max()
    return (pd.Timestamp.now() - last).days <= _REACTIVATION_STALE_DAYS


def synthesize_company_info() -> None:
    """Refresh `status`/`sector` for every ticker CVM resolves, and append delisted tickers not in
    company_info.parquet yet (with no `trade_name`, which CVM doesn't publish cleanly). Rebuilds
    the crosswalk first, so a company that just went public is found."""
    build_crosswalk()
    xwalk = pd.read_parquet(CROSSWALK_PATH)[["ticker", "cnpj", "corporate_name", "cvm_code"]]
    delist = build_delist_events().drop_duplicates("ticker", keep="last")  # ticker, cnpj, delist_date, motivo_cancel, sit
    sector_by = sector_by_ticker()

    path = config.COMPANY_INFO_PATH
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=_COLS)

    status_by_ticker = delist.set_index("ticker")["sit"]
    refreshed = existing.copy()
    known = refreshed["ticker"].isin(status_by_ticker.index)
    old_status = refreshed.loc[known, "status"].to_numpy()
    new_status = refreshed.loc[known, "ticker"].map(status_by_ticker).to_numpy()

    # Block the risky direction (existing status not ATIVO -> CVM says ATIVO)
    # unless the ticker's own price history confirms it's actually still trading.
    reactivating = (old_status != "ATIVO") & (new_status == "ATIVO")
    blocked = 0
    for i in np.flatnonzero(reactivating):
        if not _recently_traded(refreshed.loc[known].iloc[i]["ticker"]):
            new_status[i] = old_status[i]  # keep the old (non-ATIVO) status
            blocked += 1

    changed = known.copy()
    changed[known] = old_status != new_status
    refreshed.loc[known, "status"] = new_status

    # CVM's sector wins; the existing value stays where CVM has none.
    has_sector = refreshed["ticker"].isin(sector_by.index)
    refreshed.loc[has_sector, "sector"] = refreshed.loc[has_sector, "ticker"].map(sector_by)

    new_tickers = delist[~delist["ticker"].isin(existing["ticker"])].merge(
        xwalk, on=["ticker", "cnpj"], how="left")
    new_rows = pd.DataFrame({
        "ticker": new_tickers["ticker"],
        "ticker_primary": new_tickers["ticker"],
        "corporate_name": new_tickers["corporate_name"],
        "trade_name": None,
        "cvm_code": new_tickers["cvm_code"],
        "cnpj": new_tickers["cnpj"],
        "sector": new_tickers["ticker"].map(sector_by),
        "status": new_tickers["sit"],
    })

    out = (pd.concat([refreshed, new_rows], ignore_index=True)
             .drop_duplicates("ticker", keep="last"))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    log.info("company_info: %d status change(s) (%d reactivation(s) blocked as stale), "
              "+%d new row(s) -> %d total",
              int(changed.sum()), blocked, len(new_rows), len(out))
