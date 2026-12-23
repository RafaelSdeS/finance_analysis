"""
manifest.py — reproducibility manifest, split config and immutable dataset_v{N} snapshots.
Written once per build, after the parquet is on disk.
"""

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .paths import OUTPUT_PATH, ROOT, SCALER_DIR, SPLIT_CONFIG_PATH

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

def write_manifest(dataset=None, dropped_no_fundamentals=None, output_path=None, parquet_path=None,
                    survivorship_coverage=None):
    """Reproducibility record and per-column statistics for one build, saved next to the parquet.
    Comparing two manifests reveals distribution drift that schema checks miss.

    parquet_path: read statistics from disk one column at a time instead of from `dataset`,
        which can then be omitted. The full US panel takes ~20GB in memory.
    dropped_no_fundamentals: tickers excluded for having no fundamentals, and why.
    survivorship_coverage: per-year frame from sec.universe.compute_coverage() (US only).
    The last two are recorded as "not tracked" when None.
    """
    # resolved at call time, so tests can monkeypatch OUTPUT_PATH
    if output_path is None:
        output_path = OUTPUT_PATH

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=ROOT,
        ).stdout.strip() or "unknown"
    except OSError:
        commit = "unknown"

    def _f(x):
        return None if pd.isna(x) else round(float(x), 6)

    def _col_stats(s):
        return {
            "nan_pct": round(float(s.isna().mean()) * 100, 2),
            "mean": _f(s.mean()),
            "std": _f(s.std()),
            "p1": _f(s.quantile(0.01)),
            "p50": _f(s.quantile(0.50)),
            "p99": _f(s.quantile(0.99)),
        }

    if parquet_path is not None:
        pf = pq.ParquetFile(parquet_path)
        # schema only, no rows read
        empty = pf.schema_arrow.empty_table().to_pandas()
        columns = list(empty.columns)
        numeric_cols = list(empty.select_dtypes(include="number").columns)

        rows = pf.metadata.num_rows
        tickers = int(pd.read_parquet(parquet_path, columns=["ticker"])["ticker"].nunique())
        trade_date = pd.read_parquet(parquet_path, columns=["trade_date"])["trade_date"]
        date_min, date_max = str(trade_date.min().date()), str(trade_date.max().date())
        del trade_date

        column_stats = {
            c: _col_stats(pd.read_parquet(parquet_path, columns=[c])[c])
            for c in numeric_cols
        }
    else:
        rows = len(dataset)
        tickers = int(dataset["ticker"].nunique())
        date_min = str(dataset["trade_date"].min().date())
        date_max = str(dataset["trade_date"].max().date())
        columns = list(dataset.columns)
        numeric = dataset.select_dtypes(include="number")
        column_stats = {c: _col_stats(numeric[c]) for c in numeric.columns}

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "rows": rows,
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
        "column_stats": column_stats,
    }
    path = output_path.with_suffix(".manifest.json")
    path.write_text(json.dumps(manifest, indent=1))
    print(f"Manifest saved to: {path}")
    return manifest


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


def write_split_config(dataset, train_frac=0.7, val_frac=0.15, path=None):
    """Save the split boundaries as JSON. Consumers filter by trade_date (train: <= train_end,
    val: up to val_end, test: after it) instead of keeping three parquet copies in sync.

    Only reads dataset["trade_date"], so callers can pass a one-column frame.
    """
    if path is None:
        path = SPLIT_CONFIG_PATH
    train_end, val_end = compute_split_dates(dataset, train_frac, val_frac)
    is_train = int((dataset["trade_date"] <= train_end).sum())
    is_val = int(((dataset["trade_date"] > train_end) & (dataset["trade_date"] <= val_end)).sum())
    is_test = int((dataset["trade_date"] > val_end).sum())

    config = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_frac": train_frac,
        "val_frac": val_frac,
        "train_end": str(train_end.date()),
        "val_end": str(val_end.date()),
        "rows": {
            "train": is_train,
            "val": is_val,
            "test": is_test,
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

def _manifest_fingerprint(manifest):
    """Manifest fields that reflect actual output content (excludes build_at/git_commit)."""
    return {k: manifest[k] for k in ("rows", "tickers", "date_min", "date_max", "columns", "column_stats")}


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
    """Copy the build (parquet, manifest, split config, scalers) into the next dataset_v{N}/, so
    an experiment can cite it by name. Skipped when the content fingerprint matches the latest
    version."""
    existing = sorted(
        (int(match.group(1)), path)
        for path in OUTPUT_PATH.parent.glob("dataset_v*")
        if (match := re.fullmatch(r"dataset_v(\d+)", path.name))
    )
    latest_n, latest_dir = existing[-1] if existing else (0, None)

    if latest_dir is not None:
        prev_manifest = json.loads((latest_dir / "ml_dataset.manifest.json").read_text())
        if _manifest_fingerprint(prev_manifest) == _manifest_fingerprint(manifest):
            print(f"No content change vs {latest_dir.name} -- skipping new version.")
            return
        regressions = nan_regressions(prev_manifest, manifest)
        if regressions:
            print("WARNING: NaN% regression vs previous version:")
            for col in regressions:
                print(f"  • {col}")

    version_dir = OUTPUT_PATH.parent / f"dataset_v{latest_n + 1}"
    version_dir.mkdir()
    shutil.copy2(OUTPUT_PATH, version_dir / OUTPUT_PATH.name)
    shutil.copy2(OUTPUT_PATH.with_suffix(".manifest.json"), version_dir / "ml_dataset.manifest.json")
    shutil.copy2(SPLIT_CONFIG_PATH, version_dir / SPLIT_CONFIG_PATH.name)
    if SCALER_DIR.exists():
        shutil.copytree(SCALER_DIR, version_dir / SCALER_DIR.name)
    print(f"Versioned snapshot saved to: {version_dir}")
