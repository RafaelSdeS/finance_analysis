"""runlog.py — one line per collection run in data/raw/<market>/collections.jsonl: what ran, with
which code and library versions, and everything that was not collected.

Collectors log at ERROR whatever they failed to collect, and carry on. Without this record a run
that lost 50 tickers looks the same as a complete one.
"""

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.provenance import provenance


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def recorded(raw_dir: Path, **what):
    """Record the block as one run. Yields the entry, so the caller can set entry["ok"]."""
    errors: list[str] = []
    handler = logging.Handler(level=logging.ERROR)
    handler.emit = lambda record: errors.append(record.getMessage())
    logging.getLogger().addHandler(handler)
    entry = {"started": _now(), **what, "ok": True}
    try:
        yield entry
    except BaseException as e:  # Ctrl-C and SystemExit too: the run did stop halfway
        entry["ok"] = False
        errors.append(f"aborted: {e!r}")
        raise
    finally:
        logging.getLogger().removeHandler(handler)
        entry |= {"finished": _now(), "errors": errors, **provenance()}
        raw_dir.mkdir(parents=True, exist_ok=True)
        with open(raw_dir / "collections.jsonl", "a") as f:
            f.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")
