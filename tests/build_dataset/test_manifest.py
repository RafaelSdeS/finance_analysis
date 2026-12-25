#!/usr/bin/env python3
"""
write_manifest's lookahead_tainted_columns and column_units fields.
"""


import numpy as np
import pandas as pd

from src.build_dataset import manifest as bmd


def _manifest(tmp_path, dataset, **kwargs):
    path = tmp_path / "ml_dataset.parquet"
    dataset.to_parquet(path, index=False)
    return bmd.write_manifest(parquet_path=path, **kwargs)


def test_manifest_records_lookahead_tainted_columns_present_in_dataset(tmp_path) -> None:
    """status is a current-day snapshot joined onto every historical row (see
    merge_company_info) -- a model trained on it at a 2012 row would see 2026
    knowledge of whether the company survived. write_manifest must record this
    mechanically (not just as a CLAUDE.md caveat) so any future training/
    scaling consumer can check it programmatically."""
    dataset = pd.DataFrame({
        "ticker": ["A", "A", "B"],
        "trade_date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01"]),
        "status": ["ATIVO", "ATIVO", "CANCELADA"],
        "pl": [10.0, 11.0, 5.0],
    })

    manifest = _manifest(tmp_path, dataset)

    assert manifest["lookahead_tainted_columns"] == ["status"]


def test_manifest_flags_sector_derived_columns_as_tainted(tmp_path) -> None:
    """The 6 cross_sectional.py columns engineered from the same static,
    current-day `sector` join (pl_zscore_sector, div_yield_sector_percentile,
    momentum_vs_sector_*) must be recorded alongside `status` -- dropping
    only raw status/sector isn't enough, since these numeric features carry
    the same taint laundered into a clean-looking z-score/percentile/
    momentum figure (2026-07-24 audit)."""
    dataset = pd.DataFrame({
        "ticker": ["A", "B"],
        "trade_date": pd.to_datetime(["2020-01-01", "2020-01-01"]),
        "status": ["ATIVO", "CANCELADA"],
        "pl_zscore_sector": [0.5, -0.5],
        "div_yield_sector_percentile": [0.2, 0.8],
        "momentum_vs_sector_1m": [0.01, -0.01],
        "pl": [10.0, 5.0],
    })

    manifest = _manifest(tmp_path, dataset)

    assert set(manifest["lookahead_tainted_columns"]) == {
        "status", "pl_zscore_sector", "div_yield_sector_percentile", "momentum_vs_sector_1m",
    }


def test_manifest_lookahead_tainted_columns_empty_when_absent(tmp_path) -> None:
    """A dataset that never joined company_info (e.g. a narrow test fixture)
    must not claim status is tainted if the column doesn't even exist."""
    dataset = pd.DataFrame({
        "ticker": ["A"],
        "trade_date": pd.to_datetime(["2020-01-01"]),
        "pl": [10.0],
    })

    manifest = _manifest(tmp_path, dataset)

    assert manifest["lookahead_tainted_columns"] == []


def test_manifest_records_dropped_no_fundamentals_when_provided(tmp_path) -> None:
    """quality_filters.filter_tickers_with_no_fundamentals's dropped_report
    must be threaded into the manifest so this source of universe/
    survivorship bias is queryable, not just printed to a build log that
    gets thrown away (2026-07-23 audit finding)."""
    dataset = pd.DataFrame({
        "ticker": ["A"], "trade_date": pd.to_datetime(["2020-01-01"]), "pl": [10.0],
    })
    dropped = {"gap_unexplained": ["ZZZZ3"], "delisted_stale": ["DEAD3"]}

    manifest = _manifest(tmp_path, dataset, dropped_no_fundamentals=dropped)

    assert manifest["dropped_no_fundamentals"] == dropped


def test_manifest_dropped_no_fundamentals_defaults_to_not_tracked(tmp_path) -> None:
    """Callers that don't run the real Stage 2 filter pipeline (most tests,
    ad-hoc scripts) shouldn't need to fabricate a dropped_report -- the
    field must say so explicitly rather than silently claiming zero drops."""
    dataset = pd.DataFrame({
        "ticker": ["A"], "trade_date": pd.to_datetime(["2020-01-01"]), "pl": [10.0],
    })

    manifest = _manifest(tmp_path, dataset)

    assert manifest["dropped_no_fundamentals"] == "not tracked"


def test_manifest_records_macro_column_units_present_in_dataset(tmp_path) -> None:
    """selic/cdi are daily-percent rates, ipca is a monthly-percent rate --
    a unit mismatch here previously caused a Critical audit finding
    (excess_return/real_return silently treated a daily rate as annual).
    Recorded mechanically so a future direct consumer of these columns
    doesn't repeat it."""
    dataset = pd.DataFrame({
        "ticker": ["A"],
        "trade_date": pd.to_datetime(["2020-01-01"]),
        "selic": [0.05], "cdi": [0.04], "ipca": [0.4],
        "pl": [10.0],
    })

    manifest = _manifest(tmp_path, dataset)

    assert set(manifest["column_units"]) == {"selic", "cdi", "ipca"}
    assert "month" in manifest["column_units"]["ipca"]
    assert "trading day" in manifest["column_units"]["selic"]


def test_manifest_column_units_empty_when_absent(tmp_path) -> None:
    """A dataset that never merged macro series must not list units for
    columns that don't exist."""
    dataset = pd.DataFrame({
        "ticker": ["A"],
        "trade_date": pd.to_datetime(["2020-01-01"]),
        "pl": [10.0],
    })

    manifest = _manifest(tmp_path, dataset)

    assert manifest["column_units"] == {}


PANEL = pd.DataFrame({
    "ticker": ["A", "A", "B", "B"],
    "trade_date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01", "2020-01-03"]),
    "pl": [10.0, 11.0, 5.0, np.nan],
    "sector": ["Tech", "Tech", "Finance", None],
})


def test_manifest_stats_come_from_the_parquet(tmp_path) -> None:
    m = _manifest(tmp_path, PANEL)
    assert (m["rows"], m["tickers"], m["date_min"], m["date_max"]) == (4, 2, "2020-01-01", "2020-01-03")
    assert m["columns"] == list(PANEL.columns)
    assert m["column_stats"]["pl"]["nan_pct"] == 25.0
    assert "sector" not in m["column_stats"]  # non-numeric


def test_column_hash_sees_what_rounded_numeric_stats_miss(tmp_path) -> None:
    base = _manifest(tmp_path, PANEL)
    assert bmd.diff_columns(base, _manifest(tmp_path, PANEL)) == []

    # a text column, a change below the stats' rounding, and the same rows in another order
    assert bmd.diff_columns(base, _manifest(tmp_path, PANEL.assign(sector=["Tech"] * 4))) == ["sector"]
    assert bmd.diff_columns(base, _manifest(tmp_path, PANEL.assign(pl=PANEL["pl"] + 1e-9))) == ["pl"]
    assert "pl" in bmd.diff_columns(base, _manifest(tmp_path, PANEL.iloc[::-1]))


def test_raw_input_hash_changes_with_content_and_name(tmp_path) -> None:
    raw = tmp_path / "raw"
    (raw / "prices").mkdir(parents=True)
    f = raw / "prices" / "A.parquet"
    f.write_bytes(b"one")
    first = bmd.hash_raw_inputs(raw)
    assert first == bmd.hash_raw_inputs(raw)
    f.write_bytes(b"two")
    second = bmd.hash_raw_inputs(raw)
    f.rename(f.with_name("B.parquet"))
    assert len({first, second, bmd.hash_raw_inputs(raw)}) == 3


def test_dirty_flag_reflects_git_status(monkeypatch) -> None:
    from src import provenance as prov
    for status, expected in (("", False), (" M src/x.py", True), (None, None)):
        monkeypatch.setattr(prov, "_git", lambda *a, s=status: s if a[0] == "status" else "abc")
        assert prov.provenance()["git_dirty"] is expected
