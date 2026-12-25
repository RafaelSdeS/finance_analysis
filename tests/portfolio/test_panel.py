"""
test_panel.py -- load_panel computes along each ticker's own history before cutting to the universe.
"""

import numpy as np
import pandas as pd
import pytest

from src.portfolio import contrarian, panel, universe
from src.portfolio.features import feature_columns

H = 5


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """COMEBACK is in the universe in the first and the last quarter only; DEAD stops trading in
    the second and is registered as delisted in the third. LIVE is always in."""
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    rows = pd.MultiIndex.from_product([["LIVE", "COMEBACK", "DEAD"], dates], names=["ticker", "trade_date"])
    df = pd.DataFrame(index=rows).reset_index()
    df = pd.concat([df, pd.DataFrame(1.0, index=df.index, columns=sorted(
        {*feature_columns(), *contrarian.INPUT_COLS, "adj_close", "traded_amount"} - set(df.columns)))], axis=1)
    df["reference_date"] = pd.Timestamp("2019-12-31")
    df["cdi"], df["adj_close_precision_degraded"] = 0.0, 0
    df["adj_close"] = 100.0 * 1.01 ** df.groupby("ticker").cumcount()  # +1% a day
    df = df[(df["ticker"] != "DEAD") | (df["trade_date"] < "2020-05-01")]
    df.to_parquet(tmp_path / "ds.parquet")

    quarters = pd.to_datetime(["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01", "2021-01-01"])
    membership = pd.DataFrame(
        [(t, q, quarters[q], quarters[q + 1]) for t, qs in
         {"LIVE": range(4), "COMEBACK": (0, 3), "DEAD": (0, 1)}.items() for q in qs],
        columns=["ticker", "period_id", "start", "end"])
    events = pd.DataFrame({"ticker": ["DEAD"], "delist_date": pd.to_datetime(["2020-08-14"]),
                           "event_type": ["failure"], "terminal_payoff": [0.0]})
    monkeypatch.setattr(panel, "OUTPUT_PATH", tmp_path / "ds.parquet")
    monkeypatch.setattr(panel, "load_terminal_events", lambda: events)
    monkeypatch.setattr(universe, "liquid_universe",
                        lambda d, **kw: membership[membership["start"] <= d["trade_date"].max()])


def test_labels_ignore_the_years_outside_the_universe(dataset):
    p = panel.load_panel(top_n=2, horizon_td=H)
    comeback = p.df[p.df["ticker"] == "COMEBACK"].set_index("trade_date")
    assert not comeback.index.to_series().between("2020-04-01", "2020-09-30").any()

    last_before_leaving = comeback.loc[:"2020-03-31"].iloc[-1]
    assert last_before_leaving["label"] == pytest.approx(1.01 ** H - 1)  # not the jump to October
    assert last_before_leaving["label_close"] == pd.Timestamp("2020-04-07")


def test_prices_cover_the_time_outside_the_universe(dataset):
    prices = panel.load_panel(top_n=2, horizon_td=H).prices
    assert prices.loc[prices["ticker"] == "COMEBACK", "trade_date"].is_monotonic_increasing
    assert (prices["ticker"] == "COMEBACK").sum() == len(pd.bdate_range("2020-01-01", "2020-12-31"))


def test_truncate_end_hides_later_labels_and_deaths(dataset):
    def dead_tail(truncate_end):
        df = panel.load_panel(top_n=2, horizon_td=H, truncate_end=truncate_end).df
        return df[df["ticker"] == "DEAD"].tail(H)["label"]

    assert np.allclose(dead_tail(None), -1.0)
    assert dead_tail(pd.Timestamp("2020-06-30")).isna().all()  # the registry spoke in August

    cut = pd.Timestamp("2020-06-30")
    live = panel.load_panel(top_n=2, horizon_td=H, truncate_end=cut).df.query("ticker == 'LIVE'")
    assert live["trade_date"].max() == cut
    assert live["label"].tail(H).isna().all() and live["label"].iloc[-H - 1] == pytest.approx(1.01 ** H - 1)
