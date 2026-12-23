import pandas as pd
import pytest

from src.data_collection import config
from src.data_collection.yf import dividends


def test_splits_are_saved_and_one_failing_ticker_does_not_stop_the_rest(tmp_path, monkeypatch):
    class Ticker:
        def __init__(self, symbol):
            if symbol.startswith("BAD"):
                raise ValueError("boom")
            idx = pd.DatetimeIndex(["2024-05-02"], tz="America/Sao_Paulo")
            self.splits = pd.Series([2.0], index=idx) if symbol.startswith("SPL") else pd.Series(dtype=float)

    monkeypatch.setattr(dividends.yf, "Ticker", Ticker)
    monkeypatch.setattr(dividends, "_retry", lambda fn, label: fn())
    monkeypatch.setattr(config, "YF_RATE_LIMIT_SLEEP", 0)
    monkeypatch.setattr(config, "CORP_EVENTS_PATH", tmp_path / "events.parquet")
    dividends.collect_splits_yf(["BAD3", "NONE3", "SPLA3", "SPLB4"], "update")
    saved = pd.read_parquet(tmp_path / "events.parquet")
    assert saved["ticker"].tolist() == ["SPLA3", "SPLB4"] and saved["factor"].tolist() == [2.0, 2.0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
