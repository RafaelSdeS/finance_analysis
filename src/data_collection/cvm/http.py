"""cvm/http.py — download with retry for CVM open data: yearly zips of semicolon-separated latin-1
CSVs, all at the same URL shape.
"""

import csv
import io
import logging
import re
import zipfile

import requests

log = logging.getLogger("cvm")

DOC_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/{doc}/DADOS/{doc_l}_cia_aberta_{year}.zip"
# Earlier years 404. FCA trading codes are blank before 2018, so tickers can only be recovered
# from then on.
# this constant.
START_YEAR = 2010
TIMEOUT = (15, 120)  # (connect, read) — fail fast on a stalled CVM connection
RETRIES = 2


def fetch_zip(doc: str, year: int) -> zipfile.ZipFile | None:
    """One CVM yearly zip (FCA/DFP/ITR/FRE); None when the year isn't published (404)."""
    url = DOC_URL.format(doc=doc.upper(), doc_l=doc.lower(), year=year)
    log.info("%s %d: downloading...", doc, year)
    for attempt in range(RETRIES + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT)
            break
        except requests.RequestException as e:
            if attempt == RETRIES:
                log.warning("%s %d: network error after %d attempts: %s",
                            doc, year, RETRIES + 1, e)
                return None
            log.warning("%s %d: %s — retrying (%d/%d)", doc, year,
                        type(e).__name__, attempt + 1, RETRIES)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    try:
        return zipfile.ZipFile(io.BytesIO(resp.content))
    except zipfile.BadZipFile as e:
        log.warning("%s %d: corrupt zip: %s", doc, year, e)
        return None


def fetch_csv_url(url: str) -> str | None:
    """GET with retry for a CSV that isn't in a yearly zip. None on 404 or when retries run out."""
    for attempt in range(RETRIES + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT)
            break
        except requests.RequestException as e:
            if attempt == RETRIES:
                log.warning("fetch_csv_url %s: network error after %d attempts: %s",
                            url, RETRIES + 1, e)
                return None
            log.warning("fetch_csv_url %s: %s — retrying (%d/%d)",
                        url, type(e).__name__, attempt + 1, RETRIES)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.content.decode("latin-1")


def read_csv(zf: zipfile.ZipFile, name: str) -> list[dict]:
    try:
        raw = zf.read(name).decode("latin-1")
    except KeyError:
        return []
    return list(csv.DictReader(io.StringIO(raw), delimiter=";"))


def digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")
