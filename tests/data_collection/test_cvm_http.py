"""
test_cvm_http.py -- which CVM years are downloaded again, and what an outage does. Offline.
"""

from datetime import date
from unittest import mock

import pandas as pd
import pytest
import requests

from src.data_collection import config
from src.data_collection.cvm import http


@pytest.fixture
def cvm(tmp_path, monkeypatch):
    """Two years closed, 2016 on: a collection run in March 2017."""
    monkeypatch.setattr(config, "CVM_DIR", tmp_path)
    monkeypatch.setattr(http, "START_YEAR", 2014)
    monkeypatch.setattr(http, "date", mock.Mock(today=lambda: date(2017, 3, 15)))
    return tmp_path


def _parse(zf, year):
    return pd.DataFrame({"version": [zf]})


def test_last_year_is_downloaded_again(cvm, monkeypatch):
    """The 2016 annual reports arrive in February and March 2017. A cache of 2016 written in
    December holds almost none of them."""
    for year in (2014, 2016):
        pd.DataFrame({"version": ["old"]}).to_parquet(cvm / f"x_{year}.parquet")
    published = {2015: "new", 2016: "new"}  # 2017 is a 404
    fetched = []
    monkeypatch.setattr(http, "fetch_zip", lambda doc, year: fetched.append(year) or published.get(year))

    paths = http.refresh_years("DFP", "x", _parse)
    assert fetched == [2015, 2016, 2017]  # 2014 is closed and cached
    assert {p.name: pd.read_parquet(p)["version"].item() for p in paths} == {
        "x_2014.parquet": "old", "x_2015.parquet": "new", "x_2016.parquet": "new"}


def test_a_year_without_rows_is_not_cached(cvm, monkeypatch):
    monkeypatch.setattr(http, "fetch_zip", lambda doc, year: "zip")
    assert http.refresh_years("DFP", "x", lambda zf, year: None) == []


def test_outage_raises_and_404_does_not(monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    monkeypatch.setattr(requests, "get", mock.Mock(side_effect=requests.ConnectionError("down")))
    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        http.fetch_zip("DFP", 2016)
    monkeypatch.setattr(requests, "get", mock.Mock(return_value=mock.Mock(status_code=404)))
    assert http.fetch_zip("DFP", 2016) is None
