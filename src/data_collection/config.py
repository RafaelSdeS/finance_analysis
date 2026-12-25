"""
config.py — shared configuration for the data collection pipeline.

Loads .env, defines tickers, paths, API endpoints and collection constants. Prototype and
full-scale differ only in the ticker list and checkpoint dir.
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def load_env(path: Path = PROJECT / ".env") -> None:
    """Minimal .env loader. ponytail: 4 lines beats a python-dotenv dependency."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())


load_env()

# --- Secrets ---
BOLSAI_API_KEY = os.environ.get("BOLSAI_API_KEY")
# Free tier (25 req/day). Only validate_us_vs_vendor.py's price cross-check uses it;
# unset means that section is skipped.
ALPHAVANTAGE_API_KEY = os.environ.get("ALPHAVANTAGE_API_KEY")
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
# SEC asks for a descriptive user agent identifying the requester; set a real contact in .env.
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "finance-analysis-research contact@example.com")

# --- Endpoints ---
BOLSAI_BASE = "https://api.usebolsai.com/api/v1"
BCB_BASE = "https://api.bcb.gov.br/dados/serie/bcdata.sgs"

# --- Tickers ---
# Prototype: small representative sample (validated against yfinance).
PROTOTYPE_TICKERS = ["PETR4", "VALE3", "WEGE3"]
# Full-scale: every ATIVO ticker plus everything on disk (br/pipeline.price_universe).
# Benchmarks: prices only (no fundamentals/dividends); used for performance comparison.
BENCHMARK_TICKERS = ["BOVA11"]  # iShares Bovespa ETF (IBOV index proxy)

# --- BCB macro series IDs ---
# selic=11, NOT 432 (that is the annual meta target).
# Units differ, and mixing them up corrupts every rate feature:
#   selic, cdi: DAILY rate in percent (0.0534 means 0.0534%/day)
#   ipca:       MONTHLY rate in percent (0.62 means 0.62% for that month)
BCB_SERIES = {"selic": 11, "cdi": 12, "ipca": 433}

# --- FRED (US macro) series IDs ---
# Keyless (fredgraph.csv). Frequency and unit per series; check before combining any two:
#   FEDFUNDS    monthly,   percent (effective fed funds rate)
#   DGS2/10/30  daily,     percent (constant-maturity Treasury yield)
#   CPIAUCSL/NS monthly,   index (1982-84=100) -- a LEVEL, not a rate; pct_change downstream
#   PPIACO      monthly,   index
#   UNRATE      monthly,   percent
#   GDPC1       quarterly, billions of chained 2017 dollars
#   INDPRO      monthly,   index (2017=100)
#   T10Y2Y      daily,     percentage points (10y-2y spread, already differenced)
#   VIXCLS      daily,     index points
#   DTWEXBGS    daily,     index (broad trade-weighted USD)
#   M2SL        monthly,   billions of dollars
#   DTB3        daily,     percent (3-month T-bill, annualized) -- the US analogue of `selic`.
#               Must be daily: merge_macro_us's `selic_trend_20d` shifts 20 ROWS, which on
#               the monthly fed_funds would be 20 months.
FRED_BASE = "https://fred.stlouisfed.org/graph"
FRED_SERIES = {
    "fed_funds": "FEDFUNDS", "treasury_2y": "DGS2", "treasury_10y": "DGS10",
    "treasury_30y": "DGS30", "cpi_sa": "CPIAUCSL", "cpi_nsa": "CPIAUCNS",
    "ppi": "PPIACO", "unemployment": "UNRATE", "real_gdp": "GDPC1",
    "industrial_production": "INDPRO", "term_spread_10y2y": "T10Y2Y",
    "vix": "VIXCLS", "dollar_index": "DTWEXBGS", "m2": "M2SL",
    "risk_free_3m": "DTB3",
}

# --- Collection limits ---
PRICE_LIMIT = 5000          # API hard cap per request (6000 -> 422)
# ponytail: the API rejects limit >= 90, and 80 quarters covers today's ~62. Past 80,
# paginate via start/end.
FUND_LIMIT = 80
PRICE_CHUNK_YEARS = 10      # ~250 trading days/yr * 10 = 2500 rows < cap
START_DATE = "2000-01-01"   # backfill floor; API returns what it has

# --- HTTP retry/backoff ---
# Number of ATTEMPTS, so 1 would mean no retry at all -- and collectors.py sends a failed
# ticker to `_mark_skip()`, a persistent negative cache.
MAX_RETRIES = 3
BACKOFF_BASE = 1            # seconds; wait = min(BACKOFF_BASE * 2**attempt, BACKOFF_MAX)
BACKOFF_MAX = 30
HTTP_TIMEOUT = 60
RATE_LIMIT_SLEEP = 0.3      # polite pause between per-ticker calls (BolsAI, a paid/permissive API)

# yfinance is an unofficial scraper. At 0.3s per ticker Yahoo starts throttling after a few
# hundred tickers, returning "possibly delisted" for live ones; 0.5s held over 330 cold
# tickers with no such onset. Separate from RATE_LIMIT_SLEEP so BolsAI runs aren't slowed.
YF_RATE_LIMIT_SLEEP = 0.5

# --- Paths ---
RAW_DIR = PROJECT / "data/raw"
BR_RAW_DIR = RAW_DIR / "br"         # BR-market raw data root (prices/fundamentals/macro/...)
PRICES_DIR = BR_RAW_DIR / "prices"
FUND_DIR = BR_RAW_DIR / "fundamentals"
MACRO_DIR = BR_RAW_DIR / "macro"
COMPANY_DIR = BR_RAW_DIR / "company_info"
COMPANY_INFO_PATH = COMPANY_DIR / "company_info.parquet"
DIVIDENDS_DIR = BR_RAW_DIR / "dividends"
CORP_EVENTS_DIR = BR_RAW_DIR / "corporate_events"
CORP_EVENTS_PATH = CORP_EVENTS_DIR / "corporate_events.parquet"
# Hand-maintained rename/merger map. Lives with the code, not under data/: no collector
# can regenerate it, and a missing copy must fail loudly rather than skip the splice.
CONTINUITY_PATH = Path(__file__).resolve().parent / "br/ticker_continuity.json"
CVM_DIR = BR_RAW_DIR / "cvm"           # CVM open-data caches (crosswalk, statements, shares)
US_RAW_DIR = RAW_DIR / "us"         # US-market raw data root (prices/fundamentals/macro)
US_MACRO_DIR = US_RAW_DIR / "macro"
US_PRICES_DIR = US_RAW_DIR / "prices"
US_SEC_DIR = US_RAW_DIR / "sec"      # EDGAR full-index cache, universe roster, CIK<->ticker crosswalk
US_COMPANY_INFO_PATH = US_SEC_DIR / "company_info.parquet"  # SIC code/description per CIK
US_FUNDAMENTALS_DIR = US_RAW_DIR / "fundamentals"
US_DIVIDENDS_DIR = US_RAW_DIR / "dividends"

# US prices: pure yfinance, no exchange suffix.
US_PROTOTYPE_TICKERS = ["AAPL", "GE", "KO", "IBM", "XOM", "PG"]
CHECKPOINT_ROOT = PROJECT / "artifacts/checkpoints"
LOG_DIR = PROJECT / "artifacts/logs/collection"

# --- Collection limits ---
DIVIDENDS_YEARS = 20  # API max; covers full history

# --- Source per data type, for every mode (see docs/archive/BOLSAI_EXIT_PLAN.md) ---
# "bolsai" opts one data type back into the paid path. There is no yfinance collector for BR
# fundamentals on purpose: its Brazilian financials are wrong in level, not just thin.
DATA_SOURCE = {"prices": "yfinance", "fundamentals": "cvm", "dividends": "yfinance"}
YF_SUFFIX = ".SA"
YF_RETRIES = 3
YF_RETRY_SLEEP = 2          # seconds; doubles each retry
TICKER_ALIASES: dict[str, str] = {}  # old_ticker -> new_yf_ticker, hand-maintained on B3 renames
YFINANCE_ONLY_TICKERS = {"BOVA11"}  # ETFs/benchmarks not in BolsAI; always fetch from yfinance


def setup_logging(prefix: str) -> None:
    """Log to stdout and to LOG_DIR/{prefix}-{timestamp}.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(LOG_DIR / f"{prefix}-{datetime.now():%Y%m%d-%H%M%S}.log")],
    )
