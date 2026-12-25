#!/usr/bin/env python3
"""
dataset_v{N} snapshot versioning (sync_dataset_version).
"""

import json

import pytest

from src.build_dataset import manifest as bmd

BASE_MANIFEST = {
    "content_sha256": "c1",
    "column_hashes": {"ticker": "h1", "close": "h2"},
    "column_stats": {"close": {"mean": 10.0}},
}
CHANGED = dict(BASE_MANIFEST, content_sha256="c2", column_hashes={"ticker": "h1", "close": "other"})


@pytest.fixture
def build(tmp_path, monkeypatch):
    """build(manifest): writes the build's files and syncs the version. Returns the version names."""
    for name, file in (("OUTPUT_PATH", "ml_dataset.parquet"), ("SPLIT_CONFIG_PATH", "split_config.json"),
                       ("TERMINAL_EVENTS_PATH", "terminal_events.parquet")):
        monkeypatch.setattr(bmd, name, tmp_path / file)
        (tmp_path / file).write_text(f"fake {file}")

    def _build(manifest, **run_info):
        manifest = dict(manifest, **run_info)
        (tmp_path / "ml_dataset.manifest.json").write_text(json.dumps(manifest))
        bmd.sync_dataset_version(manifest)
        return sorted(p.name for p in tmp_path.glob("dataset_v*"))
    return _build


def test_first_build_creates_a_complete_v1(tmp_path, build) -> None:
    assert build(BASE_MANIFEST) == ["dataset_v1"]
    assert sorted(p.name for p in (tmp_path / "dataset_v1").iterdir()) == [
        "ml_dataset.manifest.json", "ml_dataset.parquet", "split_config.json", "terminal_events.parquet"]


def test_unchanged_rerun_is_skipped(build) -> None:
    build(BASE_MANIFEST, built_at="t1", git_commit="a")
    assert build(BASE_MANIFEST, built_at="t2", git_commit="b") == ["dataset_v1"]


def test_content_change_creates_v2(build) -> None:
    build(BASE_MANIFEST)
    assert build(CHANGED) == ["dataset_v1", "dataset_v2"]


def test_terminal_events_change_creates_v2(tmp_path, build) -> None:
    """Labels depend on them, and no dataset column shows it."""
    build(BASE_MANIFEST)
    (tmp_path / "terminal_events.parquet").write_text("another payoff")
    assert build(BASE_MANIFEST) == ["dataset_v1", "dataset_v2"]


def test_manifest_from_before_column_hashes_creates_a_version(build) -> None:
    build({"column_stats": BASE_MANIFEST["column_stats"], "content_sha256": None})
    assert build(BASE_MANIFEST) == ["dataset_v1", "dataset_v2"]


def test_interrupted_copy_is_not_a_version(tmp_path, build, monkeypatch) -> None:
    def _boom(*a, **k):
        raise OSError("disk full")
    with monkeypatch.context() as m:
        m.setattr(bmd.shutil, "copy2", _boom)
        with pytest.raises(OSError):
            build(BASE_MANIFEST)
    assert build(BASE_MANIFEST) == ["dataset_v1"]


def test_nan_regressions_detects_increase() -> None:
    """nan_regressions reports columns whose nan_pct rose by >threshold."""
    prev = {
        "column_stats": {
            "col_a": {"nan_pct": 10.0},
            "col_b": {"nan_pct": 5.0},
            "col_c": {"nan_pct": 20.0},
        }
    }
    curr = {
        "column_stats": {
            "col_a": {"nan_pct": 11.5},  # +1.5 pp, below threshold
            "col_b": {"nan_pct": 8.0},   # +3.0 pp, exceeds threshold (2.0)
            "col_c": {"nan_pct": 20.0},  # no change
        }
    }
    regressions = bmd.nan_regressions(prev, curr, threshold=2.0)
    assert len(regressions) == 1
    assert "col_b" in regressions[0]


def test_nan_regressions_ignores_new_columns() -> None:
    """nan_regressions doesn't report columns only in the new manifest (not a regression)."""
    prev = {"column_stats": {"col_a": {"nan_pct": 10.0}}}
    curr = {
        "column_stats": {
            "col_a": {"nan_pct": 10.0},
            "col_b": {"nan_pct": 99.0},  # new column, shouldn't be reported
        }
    }
    regressions = bmd.nan_regressions(prev, curr, threshold=2.0)
    assert len(regressions) == 0


def test_nan_regressions_empty_when_no_increase() -> None:
    """nan_regressions returns empty list when no column exceeds threshold."""
    prev = {"column_stats": {"col_a": {"nan_pct": 10.0}}}
    curr = {"column_stats": {"col_a": {"nan_pct": 11.0}}}  # +1.0 pp
    regressions = bmd.nan_regressions(prev, curr, threshold=2.0)
    assert regressions == []
