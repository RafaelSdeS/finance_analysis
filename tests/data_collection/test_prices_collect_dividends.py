"""
test_prices_collect_dividends.py -- one ticker through the whole price refresh, with a fake Yahoo.

Yahoo rewrites the whole adj_close history at every dividend and split. A tail-only refresh must
notice and refetch that ticker in full, whatever stages ran before; dividends come from the same
response.
"""

import pandas as pd
import pytest

from src.data_collection import checkpoint, config
from src.data_collection.yf import prices as yfp


class Yahoo:
    """Serves `days` flat days at 10.0, adjusting history for `dividends` {day number: value} the way
    Yahoo does. Records the start of every request."""

    def __init__(self):
        self.days, self.dividends, self.starts = 0, {}, []
        self.calendar = pd.bdate_range("2026-01-05", periods=60, tz="America/Sao_Paulo")

    def Ticker(self, symbol):
        return self

    def history(self, start, auto_adjust, actions):
        self.starts.append(start)
        df = pd.DataFrame({"Open": 10.0, "High": 10.0, "Low": 10.0, "Close": 10.0, "Volume": 100,
                           "Dividends": 0.0, "Stock Splits": 0.0}, index=self.calendar[:self.days])
        df["Adj Close"] = 10.0
        for day, value in self.dividends.items():
            if day < self.days:
                df.loc[df.index[day], "Dividends"] = value
                df.loc[df.index[:day], "Adj Close"] *= 1 - value / 10
        return df[df.index >= pd.Timestamp(start, tz=df.index.tz)]


@pytest.fixture
def yahoo(tmp_path, monkeypatch):
    fake = Yahoo()
    monkeypatch.setattr(yfp, "yf", fake)
    monkeypatch.setattr(yfp, "sleep", lambda s: None)
    monkeypatch.setattr(config, "CHECKPOINT_ROOT", tmp_path / "cp")
    monkeypatch.setattr(config, "YF_RETRY_SLEEP", 0)
    monkeypatch.setattr(yfp, "_drop_incomplete_today", lambda df: df)
    fake.dir = tmp_path

    def refresh(days, dividends=True, **kw):
        fake.days, fake.starts = days, []
        yfp.collect_prices_yf(["PAYR3"], mode="test", price_dir=tmp_path / "prices", floor="2026-01-01",
                              dividend_dir=tmp_path / "dividends" if dividends else None, **kw)
        return pd.read_parquet(tmp_path / "prices/PAYR3.parquet")
    fake.refresh = refresh
    return fake


def test_quiet_ticker_costs_one_small_request(yahoo):
    yahoo.refresh(50)
    stored = yahoo.refresh(55, tail_only=True)
    assert yahoo.starts == ["2026-02-11"]  # 30 days before the 50th day, the last one stored
    assert len(stored) == 55 and (stored["adj_close"] == 10.0).all()
    assert not (yahoo.dir / "dividends/PAYR3.parquet").exists()


def test_new_dividend_refetches_the_whole_history(yahoo):
    yahoo.refresh(50)
    yahoo.dividends = {52: 1.0}
    stored = yahoo.refresh(55, tail_only=True)
    assert yahoo.starts == ["2026-02-11", "2026-01-05"]
    assert (stored["adj_close"].iloc[:52] == 9.0).all() and (stored["adj_close"].iloc[52:] == 10.0).all()
    dividends = pd.read_parquet(yahoo.dir / "dividends/PAYR3.parquet")
    assert dividends["value_per_share"].tolist() == [1.0]


def test_dividend_published_late_is_noticed_without_the_dividends_stage(yahoo):
    """The stored file is already past the ex-date: its last day has the right adj_close, only the
    days before the dividend are stale."""
    yahoo.refresh(50)
    yahoo.dividends = {45: 1.0}
    stored = yahoo.refresh(51, tail_only=True, dividends=False)
    assert (stored["adj_close"].iloc[:45] == 9.0).all() and (stored["adj_close"].iloc[45:] == 10.0).all()
    assert not (yahoo.dir / "dividends").exists()


def test_failed_refetch_does_not_advance_the_checkpoint(yahoo, monkeypatch):
    yahoo.refresh(50)
    yahoo.dividends = {52: 1.0}
    real = yahoo.history
    monkeypatch.setattr(yahoo, "history",
                        lambda start, **k: real(start, **k) if start != "2026-01-05" else real("2030-01-01", **k))
    stored = yahoo.refresh(55, tail_only=True)
    assert len(stored) == 50, "new rows on a new basis must not be appended to stale ones"
    entry = checkpoint.load("yf_prices", "test")["PAYR3"]
    assert entry["last_date"] == "2026-03-13" and entry["empty_runs"] == 1
