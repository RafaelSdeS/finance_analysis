"""sec/crosswalk.py — CIK <-> ticker mapping from SEC's company_tickers.json.

It lists current companies only: SEC clears the ticker once a company stops filing, so dead
companies can't be resolved and coverage computed from this is a lower bound. Recovery ideas
(XBRL TradingSymbol, cover pages, former names): docs/US_EQUITIES_EXPANSION_PLAN.md §4.3.
"""

import json
import logging

import pandas as pd

from .. import config
from . import http

log = logging.getLogger("sec")

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
CROSSWALK_PATH = config.US_SEC_DIR / "cik_ticker_crosswalk.parquet"

# company_tickers.json sometimes points at a new holding-company shell with almost no filings,
# while the real history stays under the old CIK. It is an override rather than a patch to the
# file because every refetch would undo a patch.
#   XOM: 2115436 (shell, no filings) -> 34088 (133 filings)
#   BLK: 2012383 (shell, 1 filing)   -> 1364742 (73 filings since 2006)
# Before adding one, check that it isn't a genuinely new company (spin-off, IPO or merger).
CIK_OVERRIDES = {
    "XOM": 34088,
    "BLK": 1364742,
}


def build_crosswalk_tier1() -> pd.DataFrame:
    """CIK -> ticker for every currently-listed company (survivors only)."""
    resp = http.get(TICKERS_URL)
    if resp is None:
        raise RuntimeError(f"failed to fetch SEC ticker crosswalk from {TICKERS_URL}")
    data = json.loads(resp.text)
    df = pd.DataFrame(data.values())  # columns: cik_str, ticker, title
    df = df.rename(columns={"cik_str": "cik", "title": "company_name"})
    df["cik"] = df["cik"].astype("Int64")
    df["tier"] = 1
    for ticker, cik in CIK_OVERRIDES.items():
        df.loc[df["ticker"] == ticker, "cik"] = cik
    config.US_SEC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CROSSWALK_PATH, index=False)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(message)s")
    df = build_crosswalk_tier1()
    log.info("tier-1 crosswalk: %d CIK->ticker rows (current listings only)", len(df))
