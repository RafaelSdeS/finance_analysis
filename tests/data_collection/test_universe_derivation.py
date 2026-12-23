#!/usr/bin/env python3
"""
Which tickers a BR collection covers, and which stages run, for both entrypoints
(br/pipeline.py and refresh.py). Every failure pinned here was silent: the run logged
DONE while leaving tickers or tables stale.

Run from project root: python tests/data_collection/test_universe_derivation.py
"""

import sys
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_collection import config, refresh
from src.data_collection.br import pipeline


@pytest.fixture
def br(tmp_path, monkeypatch):
    """Empty BR data dir with every collector mocked. `br.calls` records what ran, in
    order; `br.disk(...)` puts tickers on disk; `br.company_info` is what that stage writes."""
    monkeypatch.setattr(config, "COMPANY_INFO_PATH", tmp_path / "company_info.parquet")
    monkeypatch.setattr(config, "PRICES_DIR", tmp_path / "prices")
    monkeypatch.setattr(config, "BOLSAI_API_KEY", "")
    config.PRICES_DIR.mkdir()

    state = mock.Mock(calls=[], company_info={"PETR4": "ATIVO", "AMER3": "CANCELADA", "GONE3": "CANCELADA"})
    state.disk = lambda *ts: [(config.PRICES_DIR / f"{t}.parquet").touch() for t in ts]

    def record(name):
        return lambda tickers=None, *a, **k: state.calls.append((name, tickers))

    def write_company_info():
        state.calls.append(("company_info", None))
        pd.DataFrame(state.company_info.items(), columns=["ticker", "status"]) \
            .to_parquet(config.COMPANY_INFO_PATH)

    monkeypatch.setattr(pipeline.cvm_filing_dates, "collect_filing_dates", record("filing_dates"))
    monkeypatch.setattr(pipeline.macro, "collect_macro", record("macro"))
    monkeypatch.setattr(pipeline.cvm_company_info, "synthesize_company_info", write_company_info)
    monkeypatch.setattr(pipeline.cvm_sectors, "build_sectors", record("sectors"))
    monkeypatch.setattr(pipeline.yf_dividends, "collect_splits_yf", record("corporate_events"))
    monkeypatch.setattr(pipeline.collect_delisted, "collect", record("delisted"))
    monkeypatch.setattr(pipeline, "_collect", lambda name, tickers, mode: state.calls.append((name, tickers)))
    monkeypatch.setattr(refresh, "collect_prices_yf", record("prices"))
    return state


ENTRYPOINTS = {
    "pipeline": lambda: pipeline.run("update"),
    "refresh": lambda: refresh._refresh_br(set(refresh.ALL_STAGES), full=False, workers=1),
}


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_prices_cover_active_on_disk_and_benchmark(br, entrypoint):
    br.disk("AMER3")  # still trades, but its company reads CANCELADA
    ENTRYPOINTS[entrypoint]()
    # GONE3 is neither ATIVO nor on disk: collect_delisted's job, not a refresh's
    assert dict(br.calls)["prices"] == ["AMER3", "BOVA11", "PETR4"]


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_filing_dates_refresh_before_company_info(br, entrypoint):
    """Without it a new quarter's availability date is the statutory deadline, which is
    lookahead for anyone who filed late."""
    ENTRYPOINTS[entrypoint]()
    ran = [name for name, _ in br.calls]
    assert ran.index("filing_dates") < ran.index("company_info") < ran.index("prices")


def test_cold_start_uses_the_company_info_it_just_built(br):
    assert pipeline.run("update")
    assert dict(br.calls)["prices"] == ["BOVA11", "PETR4"]
    assert dict(br.calls)["fundamentals"] == ["PETR4"]


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_empty_universe_fails_instead_of_reporting_done(br, entrypoint):
    br.company_info = {"GONE3": "CANCELADA"}
    if entrypoint == "pipeline":
        assert pipeline.run("update") is False
    else:
        with pytest.raises(SystemExit):
            ENTRYPOINTS[entrypoint]()
    assert "prices" not in dict(br.calls)


def test_requested_tickers_limit_every_per_ticker_stage(br):
    br.disk("AMER3", "PETR4")
    assert pipeline.run("full_scale", ["AMER3"])
    assert dict(br.calls)["prices"] == ["AMER3", "BOVA11"]
    assert dict(br.calls)["fundamentals"] == []


@pytest.mark.parametrize("mode, key, requested, expected", [
    ("full_scale", "sk_x", None, True),
    ("full_scale", "", None, False),
    ("full_scale", "sk_x", ["PETR4"], False),
    ("update", "sk_x", None, False),
])
def test_paid_delisted_backfill_only_on_keyed_whole_universe_full_scale(
        br, monkeypatch, mode, key, requested, expected):
    monkeypatch.setattr(config, "BOLSAI_API_KEY", key)
    assert pipeline.run(mode, requested)
    ran = [name for name, _ in br.calls]
    assert ("delisted" in ran) is expected
    if expected:
        assert ran.index("prices") < ran.index("delisted") < ran.index("fundamentals")


def test_steps_run_only_what_was_asked(br):
    assert pipeline.run("update", steps=("company_info", "filing_dates"))
    assert [name for name, _ in br.calls] == ["filing_dates", "company_info"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
