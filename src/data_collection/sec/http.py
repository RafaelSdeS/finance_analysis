"""sec/http.py — the one throttled, retrying GET every sec/ module uses. SEC needs no key, but
asks for a descriptive User-Agent and allows 10 requests/s per IP.
"""

import gzip
import hashlib
import logging
import threading
import time
from pathlib import Path

import requests

from .. import config

log = logging.getLogger("sec")

TIMEOUT = (15, 120)  # (connect, read)
RETRIES = 2
MIN_INTERVAL = 0.12  # SEC's 10 req/s cap -> floor 0.1s; 0.12 leaves margin
BACKOFF_BASE = 2  # seconds; doubles each retry (2s, 4s, ...)

_last_request = 0.0
_lock = threading.Lock()  # shared by all threads, or together they would exceed the cap

# On-disk cache for /Archives/ documents only. A filed document never changes, and full rebuilds
# read the same ones again. companyfacts gets restatements, so it is never cached.
ARCHIVE_CACHE_DIR = config.US_SEC_DIR / "archive_cache"


def _is_archive_url(url: str) -> bool:
    return url.startswith("https://www.sec.gov/Archives/")


def _cache_path(url: str) -> Path:
    return ARCHIVE_CACHE_DIR / f"{hashlib.sha256(url.encode()).hexdigest()}.txt.gz"


class _CachedResponse:
    """Stand-in for requests.Response on a cache hit; callers only read .text."""
    __slots__ = ("text",)

    def __init__(self, text: str):
        self.text = text


def _throttle():
    global _last_request
    with _lock:
        wait = MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def get(url: str) -> requests.Response | None:
    """One throttled GET with retries on connection errors and bad statuses. None on 404, which is
    expected for missing quarters and CIKs, or once retries run out.

    Successful /Archives/ responses are cached and skip the throttle. A None is never cached: it
    may come from a temporary failure.
    """
    cacheable = _is_archive_url(url)
    if cacheable:
        cache_path = _cache_path(url)
        if cache_path.exists():
            with gzip.open(cache_path, "rt", encoding="utf-8") as f:
                return _CachedResponse(f.read())

    for attempt in range(RETRIES + 1):
        _throttle()
        try:
            resp = requests.get(url, headers={"User-Agent": config.SEC_USER_AGENT}, timeout=TIMEOUT)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            if cacheable:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(cache_path, "wt", encoding="utf-8") as f:
                    f.write(resp.text)
            return resp
        except requests.RequestException as e:
            if attempt == RETRIES:
                log.warning("%s: network error after %d attempts: %s", url, RETRIES + 1, e)
                return None
            log.warning("%s: %s — retrying (%d/%d)", url, type(e).__name__, attempt + 1, RETRIES)
            # Back off, or every attempt burns within a fraction of a second.
            time.sleep(BACKOFF_BASE * 2 ** attempt)
    return None
