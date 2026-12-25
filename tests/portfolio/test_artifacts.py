"""
test_artifacts.py -- saved runs identify what produced them, and every configuration is counted.
"""

import json

import pandas as pd
import pytest

from src.portfolio import artifacts

CONFIG = {"top_n": 50, "top_frac": 0.6, "window": "full"}


@pytest.fixture(autouse=True)
def _tmp_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "BACKTEST_DIR", tmp_path)
    monkeypatch.setattr(artifacts, "TRIAL_LOG_PATH", tmp_path / "trials.csv")
    monkeypatch.setattr(artifacts, "OUTPUT_PATH", tmp_path / "ml_dataset.parquet")
    monkeypatch.setattr(artifacts, "SPLIT_CONFIG_PATH", tmp_path / "split_config.json")
    (tmp_path / "ml_dataset.manifest.json").write_text(json.dumps({"content_sha256": "abc", "built_at": "t"}))
    (tmp_path / "split_config.json").write_text(json.dumps({"train_end": "2021-11-25"}))


def test_run_round_trips_and_names_its_dataset():
    curve = pd.Series([1.0, 1.02, 1.01], index=pd.date_range("2020-01-01", periods=3))
    log = pd.DataFrame({"date": curve.index, "weights": [{"A": 0.5, "B": 0.5}] * 3})

    path = artifacts.save_run(CONFIG, {"model": {"n_estimators": 50}}, alpha_curve=curve, alpha_log=log)
    loaded = artifacts.load_run(path)
    assert loaded["config"] == CONFIG
    assert loaded["alpha_curve"].equals(curve)
    assert loaded["alpha_log"]["weights"].iloc[0] == {"A": 0.5, "B": 0.5}
    assert artifacts.latest_run() == path

    prov = json.loads((path / "provenance.json").read_text())
    assert prov["dataset"]["content_sha256"] == "abc"
    assert prov["dataset"]["split"]["train_end"] == "2021-11-25"
    assert prov["params"]["model"]["n_estimators"] == 50
    assert prov["code"]["git_commit"]


def test_trials_count_distinct_configurations():
    assert artifacts.count_trials() == artifacts.UNLOGGED_TRIALS
    artifacts.append_trial_log(CONFIG, {"rank_ic_mean": 0.1})
    artifacts.append_trial_log(CONFIG, {"rank_ic_mean": 0.2})  # same configuration, newer data
    assert artifacts.count_trials() == artifacts.UNLOGGED_TRIALS + 1

    # another driver's keys: new columns, old rows still readable
    artifacts.append_trial_log({"strategy": "optimizer", "top_n": 50, "lam": 5.0}, {"rank_ic_mean": 0.1})
    artifacts.append_trial_log(CONFIG, {"rank_ic_mean": 0.3})
    assert artifacts.count_trials() == artifacts.UNLOGGED_TRIALS + 2
    trials = pd.read_csv(artifacts.TRIAL_LOG_PATH)
    assert list(trials["top_n"]) == [50] * 4
    assert trials["lam"].notna().sum() == 1
