"""
artifacts.py -- saves backtest runs, so they can be re-analyzed without retraining, and logs every
configuration to trials.csv: the number tried is what the deflated Sharpe corrects for.
"""

import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.build_dataset.paths import OUTPUT_PATH, SPLIT_CONFIG_PATH
from src.provenance import provenance

BACKTEST_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "backtests"
TRIAL_LOG_PATH = BACKTEST_DIR / "trials.csv"

# Configurations compared before trials.csv existed: the 16 counted in PORTFOLIO_IMPROVEMENT_PLAN.md
# (Phase V), minus the two that were run again later and are in the file.
UNLOGGED_TRIALS = 14
_NOT_CONFIG = ["timestamp", "excess_cdi_sharpe", "info_ratio_vs_ew", "rank_ic_mean"]


def _config_hash(config: dict) -> str:
    """Short, stable hash of the config; names the run directory."""
    blob = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def _dataset_identity() -> dict:
    """Which dataset is on disk, and its split. `content_sha256` is equal for equal data, whenever
    it was built; None for a dataset built before the manifest recorded it."""
    manifest = json.loads(OUTPUT_PATH.with_suffix(".manifest.json").read_text())
    keys = ("content_sha256", "built_at", "git_commit", "git_dirty")
    return {**{k: manifest.get(k) for k in keys}, "split": json.loads(SPLIT_CONFIG_PATH.read_text())}


def save_run(config: dict, params: dict, **series_and_frames) -> Path:
    """Save one run and return its directory. `config`: what the caller chose, and what names the
    run. `params`: the fixed settings behind it (model, cost, embargo). Pickled, not parquet,
    because rebalance logs have a dict-valued column."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = BACKTEST_DIR / f"{stamp}_{_config_hash(config)}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config, indent=1, default=str))
    (path / "provenance.json").write_text(json.dumps(
        {"code": provenance(), "dataset": _dataset_identity(), "params": params}, indent=1, default=str))
    with open(path / "data.pkl", "wb") as f:
        pickle.dump(series_and_frames, f)
    return path


def load_run(path) -> dict:
    """Inverse of save_run: {"config": {...}, **series_and_frames}."""
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    with open(path / "data.pkl", "rb") as f:
        data = pickle.load(f)
    return {"config": config, **data}


def latest_run() -> Path:
    """Most recent run directory."""
    runs = sorted(p for p in BACKTEST_DIR.glob("*") if p.is_dir())
    if not runs:
        raise FileNotFoundError(f"no saved runs in {BACKTEST_DIR}")
    return runs[-1]


def append_trial_log(config: dict, metrics: dict) -> None:
    """Add one evaluated configuration to trials.csv. Rewrites the file, so that a config with new
    keys adds columns instead of misaligning the old rows."""
    row = pd.DataFrame([{"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         **config, **metrics}])
    if TRIAL_LOG_PATH.exists():
        # round_trip: the default parser changes the last digit of old rows at every rewrite
        old = pd.read_csv(TRIAL_LOG_PATH, float_precision="round_trip")
        row = pd.concat([old, row], ignore_index=True)
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TRIAL_LOG_PATH.with_suffix(".tmp")
    row.to_csv(tmp, index=False)
    tmp.replace(TRIAL_LOG_PATH)


def count_trials() -> int:
    """Distinct configurations ever compared: n_trials for the deflated Sharpe. Repeating one on
    newer data doesn't count again."""
    if not TRIAL_LOG_PATH.exists():
        return UNLOGGED_TRIALS
    trials = pd.read_csv(TRIAL_LOG_PATH)
    return UNLOGGED_TRIALS + len(trials.drop(columns=_NOT_CONFIG, errors="ignore").drop_duplicates())
