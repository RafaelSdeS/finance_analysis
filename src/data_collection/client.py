"""
client.py — resilient HTTP helpers shared by all collectors.

Retries with exponential backoff on 429/5xx and network errors; fails fast on
4xx client errors. Plain functions, no class — there's one client config.
"""

import logging
import time

import httpx

from . import config

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def make_client(base_url: str, api_key: str | None = None) -> httpx.Client:
    headers = {"X-API-Key": api_key} if api_key else {}
    return httpx.Client(
        base_url=base_url,
        headers=headers,
        timeout=config.HTTP_TIMEOUT,
        follow_redirects=True,
    )


def _get(client: httpx.Client, path: str, params: dict | None, read):
    """`read(response)` after a GET with retries; a ValueError from `read` is retried too."""
    problem = None
    for attempt in range(config.MAX_RETRIES):
        if attempt:
            wait = min(config.BACKOFF_BASE * 2 ** (attempt - 1), config.BACKOFF_MAX)
            log.warning("%s: %s, retry in %ds", path, problem, wait)
            time.sleep(wait)
        try:
            r = client.get(path, params=params or {})
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as e:
            problem = f"network error ({e})"
            continue
        if r.status_code in RETRYABLE_STATUS:
            problem = f"HTTP {r.status_code}"
            continue
        r.raise_for_status()  # any other 4xx is our mistake: don't retry
        try:
            return read(r)
        except ValueError:
            problem = "empty/non-JSON 200 body"
    raise RuntimeError(f"max retries exceeded for {path}: {problem}")


def get_json(client: httpx.Client, path: str, params: dict | None = None) -> dict:
    """GET returning parsed JSON. BCB intermittently answers 200 with an empty body: retried."""
    return _get(client, path, params, lambda r: r.json())


def get_text(client: httpx.Client, path: str, params: dict | None = None) -> str:
    """GET returning text (CSV/HTML)."""
    return _get(client, path, params, lambda r: r.text)
