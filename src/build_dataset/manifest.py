"""
manifest.py — reproducibility manifest, split config and immutable dataset_v{N} snapshots.
Written once per build, after the parquet is on disk.
"""

import filecmp
import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.provenance import provenance

from .paths import OUTPUT_PATH, SPLIT_CONFIG_PATH, TERMINAL_EVENTS_PATH

# Columns no model may use as features. `status` is TODAY's value joined onto every historical
# row, so a 2012 row already knows whether the company survived. The others are derived from
# `sector`, the same kind of static join, and dropping the raw column doesn't remove the taint.
# Raw `sector` carries far less outcome information and is deliberately not listed.
LOOKAHEAD_TAINTED_COLS = [
    "status",
    "pl_zscore_sector", "pvp_zscore_sector", "roe_zscore_sector", "debt_equity_zscore_sector",
    "div_yield_sector_percentile",
    "momentum_vs_sector_1m", "momentum_vs_sector_3m", "momentum_vs_sector_12m",
]

# Macro units differ by source; treating a daily rate as annual corrupts every rate feature.
COLUMN_UNITS = {
    "selic": "percent per trading day (e.g. 0.0534 = 0.0534%/day)",
    "cdi": "percent per trading day (e.g. 0.0534 = 0.0534%/day)",
    "ipca": "percent per calendar month (e.g. 0.62 = 0.62% for that month)",
    "ipca_daily_equiv": "percent per trading day (geometric decompounding of ipca, "
                         "same footing as selic/cdi -- prefer this over raw ipca "
                         "for any new feature comparing against selic/cdi)",
}


# =============================================================================
# BUILD MANIFEST
# =============================================================================

def _col_stats(s):
    def _f(x):
        return None if pd.isna(x) else round(float(x), 6)

    return {
        "nan_pct": round(float(s.isna().mean()) * 100, 2),
        "mean": _f(s.mean()),
        "std": _f(s.std()),
        "p1": _f(s.quantile(0.01)),
        "p50": _f(s.quantile(0.50)),
        "p99": _f(s.quantile(0.99)),
    }


def _col_hash(s):
    """Exact content hash, row order included. Not the parquet file's hash: that one changes with
    the batch size, which depends on the free memory."""
    return hashlib.sha256(pd.util.hash_pandas_object(s, index=False).to_numpy().tobytes()).hexdigest()


def hash_raw_inputs(raw_dir):
    """One hash over every raw parquet's path and bytes: same hash, same inputs."""
    h = hashlib.sha256()
    for f in sorted(raw_dir.rglob("*.parquet")):
        h.update(str(f.relative_to(raw_dir)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def write_manifest(parquet_path=None, raw_dir=None, dropped_no_fundamentals=None,
                    survivorship_coverage=None):
    """Reproducibility record, per-column hash and statistics for one build, saved next to the
    parquet. Two manifests with equal column_hashes hold the same data (`diff_columns`).

    The parquet is read one column at a time: the full US panel takes ~20GB in memory.
    raw_dir: the raw tree the build read, hashed.
    dropped_no_fundamentals: tickers excluded for having no fundamentals, and why.
    survivorship_coverage: per-year frame from sec.universe.compute_coverage() (US only).
    The last three are recorded as "not tracked" when None.
    """
    # resolved at call time, so tests can monkeypatch OUTPUT_PATH
    if parquet_path is None:
        parquet_path = OUTPUT_PATH

    pf = pq.ParquetFile(parquet_path)
    # schema only, no rows read
    empty = pf.schema_arrow.empty_table().to_pandas()
    columns = list(empty.columns)
    numeric_cols = set(empty.select_dtypes(include="number").columns)

    column_stats, column_hashes = {}, {}
    for c in columns:
        col = pd.read_parquet(parquet_path, columns=[c])[c]
        column_hashes[c] = _col_hash(col)
        if c in numeric_cols:
            column_stats[c] = _col_stats(col)
        if c == "ticker":
            tickers = int(col.nunique())
        elif c == "trade_date":
            date_min, date_max = str(col.min().date()), str(col.max().date())

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **provenance(),
        "raw_inputs_sha256": hash_raw_inputs(raw_dir) if raw_dir is not None else "not tracked",
        "rows": pf.metadata.num_rows,
        "tickers": tickers,
        "date_min": date_min,
        "date_max": date_max,
        "columns": columns,
        "lookahead_tainted_columns": [c for c in LOOKAHEAD_TAINTED_COLS if c in columns],
        # 100% NaN here (e.g. everything built on EBITDA in the US). Kept in the schema so BR
        # and US columns stay aligned.
        "empty_columns": sorted(c for c, s in column_stats.items() if s["nan_pct"] >= 100.0),
        "column_units": {c: u for c, u in COLUMN_UNITS.items() if c in columns},
        "dropped_no_fundamentals": dropped_no_fundamentals if dropped_no_fundamentals is not None else "not tracked",
        "survivorship_coverage": (
            survivorship_coverage.to_dict("records") if survivorship_coverage is not None else "not tracked"
        ),
        # What the build contains, whenever and by whichever commit it was made.
        "content_sha256": hashlib.sha256(json.dumps(column_hashes).encode()).hexdigest(),
        "column_hashes": column_hashes,
        "column_stats": column_stats,
    }
    path = parquet_path.with_suffix(".manifest.json")
    path.write_text(json.dumps(manifest, indent=1))
    print(f"Manifest saved to: {path}")
    if manifest["git_dirty"]:
        print("WARNING: built from uncommitted code; the commit in the manifest does not reproduce it")
    return manifest


def diff_columns(old, new):
    """Columns whose content differs between two manifests, including added and removed ones."""
    a, b = old["column_hashes"], new["column_hashes"]
    return sorted(c for c in a.keys() | b.keys() if a.get(c) != b.get(c))


# =============================================================================
# SPLIT CONFIG
# =============================================================================

def compute_split_dates(dataset, train_frac=0.7, val_frac=0.15):
    """Train/val/test cutoff dates for the whole dataset. Split over unique dates, not rows, so
    tickers with long histories don't shift the boundary."""
    dates = np.sort(dataset["trade_date"].unique())
    train_end = pd.Timestamp(dates[int(len(dates) * train_frac) - 1])
    val_end = pd.Timestamp(dates[int(len(dates) * (train_frac + val_frac)) - 1])
    return train_end, val_end


def write_split_config(dataset, built_at, path=None, frozen_path=None):
    """Save the split boundaries as JSON. Consumers filter by trade_date (train: <= train_end,
    val: up to val_end, test: after it) instead of keeping three parquet copies in sync.

    Only reads dataset["trade_date"], so callers can pass a one-column frame.
    built_at: the manifest's, so both files identify the same build.
    frozen_path: JSON with fixed train_end/val_end. Without it the boundaries are fractions of the
        calendar, so they move with every new trading day and experiments stop being comparable.
    """
    if path is None:
        path = SPLIT_CONFIG_PATH
    if frozen_path is not None:
        frozen = json.loads(frozen_path.read_text())
        train_end, val_end = pd.Timestamp(frozen["train_end"]), pd.Timestamp(frozen["val_end"])
    else:
        train_end, val_end = compute_split_dates(dataset)
    dates = dataset["trade_date"]
    if not dates.min() < train_end < val_end < dates.max():
        raise ValueError(f"split {train_end.date()} / {val_end.date()} leaves an empty train, val or "
                         f"test set: data covers {dates.min().date()} to {dates.max().date()}")

    config = {
        "built_at": built_at,
        "frozen": frozen_path is not None,
        "train_end": str(train_end.date()),
        "val_end": str(val_end.date()),
        "rows": {
            "train": int((dates <= train_end).sum()),
            "val": int(((dates > train_end) & (dates <= val_end)).sum()),
            "test": int((dates > val_end).sum()),
        },
    }
    path.write_text(json.dumps(config, indent=1))
    print(f"Split config saved to: {path}")


# =============================================================================
# FIT WINDOWS (evaluation-methodology-agnostic scaler boundaries)
# =============================================================================

@dataclass(frozen=True)
class FitWindow:
    """Rows a scaler may train on: fit_start < trade_date <= fit_end. fit_start=None means from
    the beginning. fold_id names the artifact directory when there is more than one window."""
    fold_id: str
    fit_start: Optional[pd.Timestamp]
    fit_end: pd.Timestamp


def iter_fit_windows(split_config: dict) -> list[FitWindow]:
    """Fit windows for the active split config. The only place that knows the config format:
    fitting code iterates these windows and never reads train_end, so rolling or multi-fold
    splits would change just this function."""
    train_end = pd.Timestamp(split_config["train_end"])
    return [FitWindow(fold_id="full", fit_start=None, fit_end=train_end)]


# =============================================================================
# DATASET VERSIONING
# =============================================================================

def nan_regressions(prev_manifest, manifest, threshold=2.0):
    """Columns whose NaN% rose by more than `threshold` percentage points since prev_manifest."""
    regressions = []
    prev_stats = {col: stats.get("nan_pct", 0) for col, stats in prev_manifest.get("column_stats", {}).items()}
    curr_stats = {col: stats.get("nan_pct", 0) for col, stats in manifest.get("column_stats", {}).items()}

    for col in prev_stats:
        if col in curr_stats:
            rise = curr_stats[col] - prev_stats[col]
            if rise > threshold:
                regressions.append(f"{col} ({prev_stats[col]:.2f}% → {curr_stats[col]:.2f}%)")

    return regressions


def sync_dataset_version(manifest):
    """Copy the build (parquet, manifest, split config, terminal events) into the next
    dataset_v{N}/, so an experiment can cite it by name. Skipped when the latest version already
    holds the same content."""
    existing = sorted(
        (int(match.group(1)), path)
        for path in OUTPUT_PATH.parent.glob("dataset_v*")
        if (match := re.fullmatch(r"dataset_v(\d+)", path.name))
    )
    latest_n, latest_dir = existing[-1] if existing else (0, None)

    if latest_dir is not None:
        prev_manifest = json.loads((latest_dir / "ml_dataset.manifest.json").read_text())
        prev_events = latest_dir / TERMINAL_EVENTS_PATH.name
        if (prev_manifest.get("content_sha256") == manifest["content_sha256"]
                and prev_events.exists() and filecmp.cmp(prev_events, TERMINAL_EVENTS_PATH, shallow=False)):
            print(f"No content change vs {latest_dir.name} -- skipping new version.")
            return
        if "column_hashes" in prev_manifest:
            changed = diff_columns(prev_manifest, manifest)
            print(f"{len(changed)} column(s) changed vs {latest_dir.name}: {', '.join(changed)}")
        regressions = nan_regressions(prev_manifest, manifest)
        if regressions:
            print("WARNING: NaN% regression vs previous version:")
            for col in regressions:
                print(f"  • {col}")

    # Built under another name: a copy that dies halfway must not look like a version.
    version_dir = OUTPUT_PATH.parent / f"dataset_v{latest_n + 1}"
    partial = version_dir.with_suffix(".partial")
    partial.mkdir(exist_ok=True)
    for src in (OUTPUT_PATH, OUTPUT_PATH.with_suffix(".manifest.json"), SPLIT_CONFIG_PATH, TERMINAL_EVENTS_PATH):
        shutil.copy2(src, partial / src.name)
    partial.rename(version_dir)
    print(f"Versioned snapshot saved to: {version_dir}")


if __name__ == "__main__":
    # python -m src.build_dataset.manifest A.manifest.json B.manifest.json
    # Proof that a refactor changed nothing: exits 1 and lists the columns that differ.
    changed = diff_columns(*(json.loads(open(p).read()) for p in sys.argv[1:3]))
    print("\n".join(changed) or "identical")
    sys.exit(1 if changed else 0)
