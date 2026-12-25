"""
checkpoint.py — resume state, one JSON file per collector per mode.

Enables idempotent, resumable runs: a collector reads its checkpoint to fetch
only new data, and writes it back after a successful save.
"""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from . import config

_lock = threading.Lock()


def _path(name: str, mode: str) -> Path:
    return config.CHECKPOINT_ROOT / mode / f"{name}.json"


def load(name: str, mode: str) -> dict:
    with _lock:
        p = _path(name, mode)
        if p.exists():
            return json.loads(p.read_text())
        return {}


def save(name: str, mode: str, data: dict) -> None:
    with _lock:
        p = _path(name, mode)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {**data, "last_update": datetime.now(timezone.utc).isoformat()}
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, default=str))
        tmp.replace(p)


# Probe a skipped ticker again every Nth run, so one outage can't blacklist it forever. Same as
# yf/prices.py's EMPTY_RUNS_REPROBE_INTERVAL.
SKIP_REPROBE_INTERVAL = 10


def load_skip(cp: dict) -> dict:
    """`cp["_skip"]` as {ticker: consecutive failures}. Older checkpoints store a plain list; those
    are due for a probe right away."""
    raw = cp.get("_skip", [])
    if isinstance(raw, list):
        return {t: SKIP_REPROBE_INTERVAL for t in raw}
    return dict(raw)


def should_skip(skip: dict, ticker: str) -> bool:
    """True if `ticker` is skip-listed AND this isn't its scheduled re-probe run."""
    n = skip.get(ticker, 0)
    return n > 0 and n % SKIP_REPROBE_INTERVAL != 0


def mark_skip(name: str, mode: str, cp: dict, skip: dict, ticker: str) -> None:
    """Count one more run without data for `ticker` and save. Called on skipped runs too, or a
    ticker sitting on a multiple of the interval would be probed every run. Mutates `skip`, `cp`."""
    skip[ticker] = skip.get(ticker, 0) + 1
    cp["_skip"] = dict(sorted(skip.items()))
    save(name, mode, cp)


def clear_skip(name: str, mode: str, cp: dict, skip: dict, ticker: str) -> None:
    """Clear `ticker` after a successful collection, or its old count would skip it next run."""
    if skip.pop(ticker, None) is not None:
        cp["_skip"] = dict(sorted(skip.items()))
        save(name, mode, cp)
