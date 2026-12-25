"""
test_runlog.py -- every collection run leaves a line saying what it did not collect.
"""

import json
import logging

import pytest

from src.data_collection import storage
from src.data_collection.runlog import recorded


def _lines(folder):
    return [json.loads(line) for line in (folder / "collections.jsonl").read_text().splitlines()]


def test_run_records_errors_and_outcome(tmp_path):
    log = logging.getLogger("anything")
    with recorded(tmp_path, command="refresh", stages=("prices",)) as entry:
        log.warning("retrying")
        log.error("prices PETR4: skipping after error: timeout")
        entry["ok"] = False
    with pytest.raises(KeyboardInterrupt), recorded(tmp_path, command="refresh"):
        raise KeyboardInterrupt
    log.error("after the run")

    first, second = _lines(tmp_path)
    assert (first["command"], first["stages"], first["ok"]) == ("refresh", ["prices"], False)
    assert first["errors"] == ["prices PETR4: skipping after error: timeout"]
    assert first["git_commit"] and first["packages"]["yfinance"] and first["finished"] >= first["started"]
    assert second["ok"] is False and second["errors"] == ["aborted: KeyboardInterrupt()"]


def test_interrupted_write_keeps_the_old_file(tmp_path):
    path = tmp_path / "PETR4.parquet"
    path.write_text("old history")

    class Interrupted:
        def to_parquet(self, target, index):
            target.write_text("half a fi")
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        storage.write_parquet(Interrupted(), path)
    assert path.read_text() == "old history"
