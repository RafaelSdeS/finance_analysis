"""cvm/http.py — download with retry for CVM open data: yearly zips of semicolon-separated latin-1
CSVs, all at the same URL shape.
"""

import csv
import io
import logging
import re
import time
import zipfile
from datetime import date
from pathlib import Path

import requests

from .. import config
from ..storage import write_parquet

log = logging.getLogger("cvm")

DOC_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/{doc}/DADOS/{doc_l}_cia_aberta_{year}.zip"
# Earlier years 404. FCA trading codes are blank before 2018, so tickers can only be recovered
# from then on.
START_YEAR = 2010
TIMEOUT = (15, 120)  # (connect, read) — fail fast on a stalled CVM connection
RETRIES = 2
BACKOFF_BASE = 5  # seconds; doubles each retry


def _get(url: str) -> requests.Response | None:
    """GET with retries. None on 404, which means "not published". Raises once retries run out: a
    network failure must never read as "not published", or a table is rewritten without that year."""
    for attempt in range(RETRIES + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp
        except requests.RequestException as e:
            if attempt == RETRIES:
                raise RuntimeError(f"{url}: failed after {RETRIES + 1} attempts: {e}") from e
            log.warning("%s: %s — retrying (%d/%d)", url, type(e).__name__, attempt + 1, RETRIES)
            time.sleep(BACKOFF_BASE * 2 ** attempt)


def fetch_zip(doc: str, year: int) -> zipfile.ZipFile | None:
    """One CVM yearly zip (FCA/DFP/ITR/FRE); None when the year isn't published (404)."""
    log.info("%s %d: downloading...", doc, year)
    resp = _get(DOC_URL.format(doc=doc.upper(), doc_l=doc.lower(), year=year))
    return None if resp is None else zipfile.ZipFile(io.BytesIO(resp.content))


def fetch_csv_url(url: str) -> str | None:
    """A CSV that isn't in a yearly zip. None on 404."""
    resp = _get(url)
    return None if resp is None else resp.content.decode("latin-1")


def may_still_change(year: int) -> bool:
    """This year and the previous one: the annual reports of year Y are filed during Y+1, and late
    or corrected filings keep arriving. Older years are downloaded once."""
    return year >= date.today().year - 1


def refresh_years(doc: str, prefix: str, parse) -> list[Path]:
    """Bring the per-year caches data/raw/br/cvm/{prefix}_{year}.parquet up to date and return those
    that exist. `parse(zf, year)` returns a year's frame, or None for "nothing in it"."""
    caches = []
    for year in range(START_YEAR, date.today().year + 1):
        cache = config.CVM_DIR / f"{prefix}_{year}.parquet"
        if may_still_change(year) or not cache.exists():
            zf = fetch_zip(doc, year)
            df = None if zf is None else parse(zf, year)
            if df is not None:
                write_parquet(df, cache)
                log.info("%s %d: %d rows -> %s", doc, year, len(df), cache.name)
        if cache.exists():
            caches.append(cache)
    return caches


def read_csv(zf: zipfile.ZipFile, name: str) -> list[dict]:
    try:
        raw = zf.read(name).decode("latin-1")
    except KeyError:
        return []
    return list(csv.DictReader(io.StringIO(raw), delimiter=";"))


def digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")
