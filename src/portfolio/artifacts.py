"""
artifacts.py -- saves backtest runs, so they can be re-analyzed without retraining, and logs every
run to trials.csv: the number of configurations tried is what the deflated Sharpe corrects for.
"""

import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BACKTEST_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "backtests"
TRIAL_LOG_PATH = BACKTEST_DIR / "trials.csv"


def _config_hash(config: dict) -> str:
    """Short, stable hash of the config; names the run directory."""
    blob = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def save_run(config: dict, **series_and_frames) -> Path:
    """Save one run: the parameters that define it, plus any named Series/DataFrames. Returns its
    directory. Pickled, not parquet, because rebalance logs have a dict-valued column."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"{stamp}_{_config_hash(config)}"
    path = BACKTEST_DIR / run_id
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config, indent=1, default=str))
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


def latest_run(name_contains: str = "") -> Path:
    """Most recent run directory, optionally only those whose name contains a substring."""
    runs = sorted(p for p in BACKTEST_DIR.glob("*") if p.is_dir() and name_contains in p.name)
    if not runs:
        raise FileNotFoundError(
            f"no saved runs in {BACKTEST_DIR}" + (f" matching {name_contains!r}" if name_contains else ""))
    return runs[-1]


def append_trial_log(config: dict, metrics: dict) -> None:
    """Append the config and key metrics to trials.csv; its row count is the honest n_trials."""
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **config, **metrics}
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(TRIAL_LOG_PATH, mode="a", header=not TRIAL_LOG_PATH.exists(), index=False)


if __name__ == "__main__":
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    orig_dir, orig_log = BACKTEST_DIR, TRIAL_LOG_PATH
    import src.portfolio.artifacts as _self
    _self.BACKTEST_DIR = tmp
    _self.TRIAL_LOG_PATH = tmp / "trials.csv"

    curve = pd.Series([1.0, 1.02, 1.01], index=pd.date_range("2020-01-01", periods=3))
    log = pd.DataFrame({"date": curve.index, "weights": [{"A": 0.5, "B": 0.5}] * 3})
    config = {"top_frac": 0.6, "hold_frac": 0.75, "window": "full"}

    run_path = _self.save_run(config, alpha_curve=curve, alpha_log=log)
    loaded = _self.load_run(run_path)
    assert loaded["config"] == config, "config didn't round-trip"
    assert loaded["alpha_curve"].equals(curve), "curve didn't round-trip"
    assert loaded["alpha_log"]["weights"].iloc[0] == {"A": 0.5, "B": 0.5}, "dict column didn't round-trip"
    assert _self.latest_run() == run_path, "latest_run didn't find the just-saved run"

    _self.append_trial_log(config, {"sharpe": 0.8})
    _self.append_trial_log({**config, "top_frac": 0.5}, {"sharpe": 0.6})
    trials = pd.read_csv(_self.TRIAL_LOG_PATH)
    assert len(trials) == 2, "trial log didn't accumulate rows across calls"
    assert set(trials["top_frac"]) == {0.6, 0.5}, "trial log didn't capture per-row config"

    shutil.rmtree(tmp)
    print("artifacts self-check OK | save/load round-trips config + curves + dict columns; "
          "trial log accumulates")
